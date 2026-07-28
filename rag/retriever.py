from typing import List, Optional
from pydantic import Field
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from config import EMBEDDING_MODEL, HF_TOKEN, TOP_K_RETRIEVAL
from db.queries import semantic_search

class TOSRetriever(BaseRetriever):
    """
    Custom LangChain Retriever that performs scoped semantic searches
    using SQLite and numpy-based cosine similarity.
    Embeddings are computed via HuggingFace Inference API (no local model).
    """
    doc_id: str = Field(description="The unique identifier of the TOS document to query")
    clause_type: Optional[str] = Field(default=None, description="Optional category filter for the search")
    k: int = Field(default=TOP_K_RETRIEVAL, description="Number of documents to retrieve")
    embeddings: HuggingFaceEndpointEmbeddings = Field(default=None, description="HF Inference Embeddings model")

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, **data):
        super().__init__(**data)
        if self.embeddings is None:
            self.embeddings = HuggingFaceEndpointEmbeddings(
                model=EMBEDDING_MODEL,
                huggingfacehub_api_token=HF_TOKEN,
            )

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        """Perform semantic search on SQLite database and return matching clauses."""
        # Embed query
        query_embedding = self.embeddings.embed_query(query)
        
        # Search database
        db_results = semantic_search(
            doc_id=self.doc_id,
            query_embedding=query_embedding,
            limit=self.k,
            clause_type=self.clause_type
        )
        
        # Convert to Documents
        documents = []
        for r in db_results:
            doc = Document(
                page_content=r["clause_text"],
                metadata={
                    "id": r["id"],
                    "doc_id": r["doc_id"],
                    "clause_index": r["clause_index"],
                    "clause_type": r["clause_type"],
                    "risk_level": r["risk_level"],
                    "risk_reason": r["risk_reason"],
                    "user_impact": r["user_impact"],
                    "similarity": r["similarity"],
                    **(r["metadata"] or {})
                }
            )
            documents.append(doc)
            
        return documents
