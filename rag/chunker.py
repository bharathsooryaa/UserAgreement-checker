import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class ClauseAwareSplitter:
    """
    Splits TOS documents at clause boundaries (e.g. Section 1, 2.1, ARTICLE, ALL CAPS titles)
    and classifies the resulting chunks into common TOS categories using keyword scoring.
    """
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Primary separators: Headings, section markers, numbers, double newlines, single newlines
        self.separators = [
            r"\n\s*(?=(?:Section|SECTION|Article|ARTICLE|Para|Paragraph)\s+\d+)",
            r"\n\s*(?=\d+\.\d+\s+[A-Z])",
            r"\n\s*(?=\d+\.\s+[A-Z])",
            r"\n\s*(?=[A-Z\s]{10,}\n)", # ALL CAPS titles
            "\n\n", 
            "\n", 
            " "
        ]
        
        self.splitter = RecursiveCharacterTextSplitter(
            separators=self.separators,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            is_separator_regex=True
        )

        # Keyword mapping for classification scoring
        self.category_keywords = {
            "arbitration": [
                "arbitration", "class action", "waive", "dispute resolution", "governing law", 
                "jurisdiction", "venue", "sue", "arbitrator", "individual capacity", "trial by jury"
            ],
            "data_sharing": [
                "collect", "share", "sell", "third party", "cookies", "advertising", "marketing", 
                "partners", "track", "privacy", "personal data", "information we collect"
            ],
            "liability": [
                "indemnify", "hold harmless", "limitation of liability", "maximum liability", "damages", 
                "as is", "warranty", "disclaimer", "sole risk", "consequential", "punitive"
            ],
            "ip_ownership": [
                "license", "user content", "royalty-free", "perpetual", "irrevocable", "worldwide", 
                "sub-licensable", "intellectual property", "copyright", "trademark", "patent", "own"
            ],
            "unilateral_changes": [
                "change at any time", "modify", "update terms", "check periodically", "sole discretion", 
                "amend", "right to change", "reserve the right to modify"
            ],
            "termination": [
                "terminate", "suspend", "discontinue", "sole discretion", "without notice", 
                "disable", "delete account", "deactivate", "termination of service"
            ]
        }

    def _classify_chunk(self, text: str) -> str:
        """Classify a chunk of text by keyword frequency scoring."""
        text_lower = text.lower()
        scores = {category: 0 for category in self.category_keywords}
        
        for category, keywords in self.category_keywords.items():
            for kw in keywords:
                # Count occurrences of keyword in chunk
                scores[category] += len(re.findall(r'\b' + re.escape(kw) + r'\b', text_lower))
                
        # Find category with highest positive score
        max_score = 0
        best_category = "general"
        for category, score in scores.items():
            if score > max_score:
                max_score = score
                best_category = category
                
        return best_category

    def split_text(self, text: str, doc_id: str) -> list[Document]:
        """Split raw text and return a list of Documents with metadata."""
        # Clean text basic whitespace normalization
        text = re.sub(r'\r\n', '\n', text)
        
        # Combined pattern of primary separators
        split_pattern = r'\n\s*(?=(?:Section|SECTION|Article|ARTICLE|Para|Paragraph)\s+\d+|\d+\.\d+\s+[A-Z]|\d+\.\s+[A-Z]|[A-Z\s]{10,}\n)'
        
        primary_chunks = re.split(split_pattern, text)
        
        raw_chunks = []
        for p_chunk in primary_chunks:
            p_chunk = p_chunk.strip()
            if not p_chunk:
                continue
            if len(p_chunk) <= self.chunk_size:
                raw_chunks.append(p_chunk)
            else:
                # Fall back to recursive character splitter for exceptionally long clauses
                sub_chunks = self.splitter.split_text(p_chunk)
                raw_chunks.extend([sc.strip() for sc in sub_chunks if sc.strip()])
                
        documents = []
        for idx, chunk in enumerate(raw_chunks):
            chunk = chunk.strip()
            if not chunk:
                continue
                
            clause_type = self._classify_chunk(chunk)
            
            metadata = {
                "doc_id": doc_id,
                "clause_index": idx,
                "clause_type": clause_type,
                "char_length": len(chunk)
            }
            
            doc = Document(
                page_content=chunk,
                metadata=metadata
            )
            documents.append(doc)
            
        return documents
