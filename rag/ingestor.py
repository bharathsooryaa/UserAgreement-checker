import hashlib
import time
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL, EMBEDDING_DEVICE
from rag.chunker import ClauseAwareSplitter
from db.queries import insert_document, insert_clause

class TOSIngestor:
    def __init__(self):
        self.splitter = ClauseAwareSplitter()
        
        # Load local embeddings model using langchain-huggingface
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True}
        )

    def scrape_url(self, url: str) -> str:
        """
        Scrapes a URL. Uses requests and BeautifulSoup for speed and zero setup,
        with a fallback to Playwright if the user explicitly wants JS rendering.
        """
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        
        # Try requests first (fast and robust)
        try:
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, "lxml")
            
            # Strip boilerplate tags
            for s in soup(["script", "style", "nav", "footer", "header", "aside"]):
                s.decompose()
                
            text = soup.get_text(separator="\n")
            
            # Normalize whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            cleaned_text = "\n".join(chunk for chunk in chunks if chunk)
            
            if len(cleaned_text) > 200: # Scraping successful
                return cleaned_text
        except Exception as e:
            print(f"Direct scraping failed: {e}. Trying Playwright fallback...")
            
        # Playwright fallback for JS heavy pages
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, wait_until="networkidle", timeout=30000)
                
                content = page.content()
                soup = BeautifulSoup(content, "lxml")
                
                for s in soup(["script", "style", "nav", "footer", "header", "aside"]):
                    s.decompose()
                    
                text = soup.get_text(separator="\n")
                lines = (line.strip() for line in text.splitlines())
                cleaned_text = "\n".join(line for line in lines if line)
                browser.close()
                return cleaned_text
        except Exception as pe:
            raise RuntimeError(f"Failed to scrape URL {url} using both methods. Error: {pe}")

    def parse_pdf(self, pdf_path: str) -> str:
        """Extract text from a local PDF file."""
        reader = PdfReader(pdf_path)
        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"\n--- PAGE {i+1} ---\n{page_text}")
        return "\n".join(text_parts)

    def ingest(self, source: str, title: str = None) -> str:
        """
        Ingest a TOS document.
        Computes SHA256 of source + timestamp as doc_id.
        Extracts, chunks, embeds in batches of 32, and saves to SQLite.
        Returns the doc_id.
        """
        # Determine source type
        is_url = source.startswith("http://") or source.startswith("https://")
        
        # Extract raw text
        if is_url:
            print(f"Scraping URL: {source}")
            raw_text = self.scrape_url(source)
            if not title:
                # Extract simple host as title
                from urllib.parse import urlparse
                title = urlparse(source).netloc
        elif source.lower().endswith(".pdf"):
            print(f"Parsing PDF: {source}")
            raw_text = self.parse_pdf(source)
            if not title:
                import os
                title = os.path.basename(source)
        else:
            print(f"Parsing Text/HTML File: {source}")
            with open(source, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            if not title:
                import os
                title = os.path.basename(source)

        if not raw_text.strip():
            raise ValueError("No text could be extracted from the source.")

        # Create doc_id as SHA256 hash
        timestamp = str(int(time.time()))
        doc_id = hashlib.sha256((source + timestamp).encode("utf-8")).hexdigest()[:16]
        
        # Save document
        insert_document(doc_id, source, title)
        
        # Chunk text
        docs = self.splitter.split_text(raw_text, doc_id)
        print(f"Split document into {len(docs)} clauses.")
        
        # Batch embed and insert in chunks of 32
        batch_size = 32
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            batch_texts = [d.page_content for d in batch]
            
            # Generate embeddings
            embeddings = self.embeddings.embed_documents(batch_texts)
            
            # Insert each clause
            for idx, (doc_item, emb) in enumerate(zip(batch, embeddings)):
                global_index = i + idx
                insert_clause(
                    doc_id=doc_id,
                    clause_index=global_index,
                    clause_text=doc_item.page_content,
                    clause_type=doc_item.metadata["clause_type"],
                    risk_level="unclassified",
                    embedding=emb,
                    metadata=doc_item.metadata
                )
                
        print(f"Successfully ingested document '{title}' with doc_id: {doc_id}")
        return doc_id
