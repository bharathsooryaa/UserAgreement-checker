import sqlite3
from config import DB_PATH

def get_db_connection():
    """Create a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # access columns by name
    return conn

def init_db():
    """Initialize database tables for documents and clauses."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create documents table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tos_documents (
            doc_id TEXT PRIMARY KEY,
            source_url TEXT,
            title TEXT,
            ingest_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create clauses table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tos_clauses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT,
            clause_index INTEGER,
            clause_text TEXT,
            clause_type TEXT,
            risk_level TEXT DEFAULT 'unclassified',
            risk_reason TEXT,
            user_impact TEXT,
            embedding BLOB,
            metadata TEXT,
            FOREIGN KEY(doc_id) REFERENCES tos_documents(doc_id) ON DELETE CASCADE
        )
    """)
    
    # Create index for speed
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_clauses_doc_id ON tos_clauses(doc_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_clauses_type ON tos_clauses(clause_type)")
    
    conn.commit()
    conn.close()

# Initialize database on import
init_db()
