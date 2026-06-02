import os
import sys

# Add project root to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db.connection import init_db
from db.queries import insert_document, insert_clause, semantic_search, get_clauses
from rag.ingestor import TOSIngestor

def main():
    print("=== TOS Guardian Verification ===")
    
    # 1. Initialize Database
    print("\n[1] Initializing SQLite database...")
    init_db()
    print("Database initialized successfully.")
    
    # 2. Initialize Embeddings and Chunker
    print("\n[2] Loading Ingestor (this will load sentence-transformers)...")
    ingestor = TOSIngestor()
    print("Ingestor loaded successfully.")
    
    # 3. Create a sample TOS document
    sample_tos = """
    1. ARBITRATION AND GOVERNING LAW
    Any dispute, controversy or claim arising out of or relating to this contract, including its formation or breach, shall be settled by binding arbitration in accordance with the Arbitration Rules of the American Arbitration Association. The place of arbitration shall be New York, NY.
    
    2. DATA COLLECTION AND THIRD PARTY SHARING
    We collect personal data that you provide to us, including your email address and usage details. We may sell or share this personal information, device identifier, and browsing activity with our advertising partners and other third parties for marketing purposes.
    
    3. LIMITATION OF LIABILITY
    IN NO EVENT SHALL THE COMPANY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, OR ANY LOSS OF PROFITS OR REVENUES, WHETHER INCURRED DIRECTLY OR INDIRECTLY, EXCEEDING ONE HUNDRED DOLLARS ($100).
    
    4. USER CONTENT LICENSE
    By posting user-generated content, you grant the company a perpetual, royalty-free, worldwide, sub-licensable, and transferable license to use, reproduce, modify, distribute, and display your content in any media.
    """
    
    # Write a temporary text file to ingest
    temp_file = "sample_tos.txt"
    with open(temp_file, "w") as f:
        f.write(sample_tos)
        
    print("\n[3] Ingesting sample TOS document...")
    try:
        doc_id = ingestor.ingest(temp_file, "Sample Verify TOS")
        print(f"Ingestion successful! Document ID: {doc_id}")
        
        # 4. Verify clauses
        clauses = get_clauses(doc_id)
        print(f"\nRetrieved {len(clauses)} clauses from database:")
        for c in clauses:
            print(f"- Clause {c['clause_index']} (Type: {c['clause_type']}): '{c['clause_text'][:60]}...'")
            
        # 5. Test semantic search
        print("\n[4] Testing Semantic Similarity Search...")
        query = "Can you share my email or usage history with advertisers?"
        print(f"Query: '{query}'")
        
        # Get query embedding
        query_emb = ingestor.embeddings.embed_query(query)
        results = semantic_search(doc_id, query_emb, limit=2)
        
        print("\nSearch Results (Similarity Score):")
        for r in results:
            print(f"- [{r['similarity']:.4f}] Clause {r['clause_index']} ({r['clause_type']}): '{r['clause_text']}'")
            
    finally:
        # Clean up temp file
        if os.path.exists(temp_file):
            os.remove(temp_file)
            
    print("\n=== Verification Completed Successfully ===")

if __name__ == "__main__":
    main()
