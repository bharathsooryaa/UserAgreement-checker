import json
import sqlite3
import numpy as np
from db.connection import get_db_connection

def insert_document(doc_id: str, source_url: str, title: str):
    """Insert a document record into SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR REPLACE INTO tos_documents (doc_id, source_url, title) VALUES (?, ?, ?)",
            (doc_id, source_url, title)
        )
        conn.commit()
    finally:
        conn.close()

def insert_clause(
    doc_id: str,
    clause_index: int,
    clause_text: str,
    clause_type: str,
    risk_level: str = "unclassified",
    risk_reason: str = None,
    user_impact: str = None,
    embedding: list = None,
    metadata: dict = None
):
    """Insert a clause record with its embedding BLOB."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    embedding_blob = None
    if embedding is not None:
        embedding_blob = np.array(embedding, dtype=np.float32).tobytes()
        
    metadata_str = json.dumps(metadata) if metadata else None
    
    try:
        cursor.execute(
            """
            INSERT INTO tos_clauses 
            (doc_id, clause_index, clause_text, clause_type, risk_level, risk_reason, user_impact, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, clause_index, clause_text, clause_type, risk_level, risk_reason, user_impact, embedding_blob, metadata_str)
        )
        conn.commit()
    finally:
        conn.close()

def get_document(doc_id: str):
    """Retrieve a single document's metadata."""
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM tos_documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def get_documents():
    """Retrieve all ingested documents."""
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM tos_documents ORDER BY ingest_date DESC").fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()

def get_clauses(doc_id: str, clause_type: str = None):
    """Retrieve all clauses for a specific document, optionally filtered by category."""
    conn = get_db_connection()
    try:
        if clause_type:
            rows = conn.execute(
                "SELECT * FROM tos_clauses WHERE doc_id = ? AND clause_type = ? ORDER BY clause_index ASC",
                (doc_id, clause_type)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tos_clauses WHERE doc_id = ? ORDER BY clause_index ASC",
                (doc_id,)
            ).fetchall()
        
        clauses = []
        for row in rows:
            clause = dict(row)
            # Exclude raw embedding bytes from normal fetches to save memory, or parse if needed
            if clause["embedding"]:
                clause["embedding"] = np.frombuffer(clause["embedding"], dtype=np.float32).tolist()
            if clause["metadata"]:
                clause["metadata"] = json.loads(clause["metadata"])
            clauses.append(clause)
        return clauses
    finally:
        conn.close()

def update_clause_risk(clause_id: int, risk_level: str, risk_reason: str, user_impact: str):
    """Update risk classification of a specific clause."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            UPDATE tos_clauses
            SET risk_level = ?, risk_reason = ?, user_impact = ?
            WHERE id = ?
            """,
            (risk_level, risk_reason, user_impact, clause_id)
        )
        conn.commit()
    finally:
        conn.close()

def semantic_search(doc_id: str, query_embedding: list, limit: int = 6, clause_type: str = None) -> list:
    """
    Perform local semantic search over a document's clauses.
    Loads all relevant clauses from database, computes cosine similarity in-memory using numpy,
    and returns top results sorted in descending order of similarity.
    """
    conn = get_db_connection()
    try:
        if clause_type:
            rows = conn.execute(
                "SELECT id, doc_id, clause_index, clause_text, clause_type, risk_level, risk_reason, user_impact, embedding, metadata FROM tos_clauses WHERE doc_id = ? AND clause_type = ?",
                (doc_id, clause_type)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, doc_id, clause_index, clause_text, clause_type, risk_level, risk_reason, user_impact, embedding, metadata FROM tos_clauses WHERE doc_id = ?",
                (doc_id,)
            ).fetchall()
            
        results = []
        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        
        if q_norm == 0:
            return []
            
        for row in rows:
            clause = dict(row)
            if not clause["embedding"]:
                continue
                
            c_vec = np.frombuffer(clause["embedding"], dtype=np.float32)
            c_norm = np.linalg.norm(c_vec)
            
            if c_norm == 0:
                similarity = 0.0
            else:
                similarity = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                
            clause["similarity"] = similarity
            
            # Format metadata
            if clause["metadata"]:
                clause["metadata"] = json.loads(clause["metadata"])
            # Remove raw blob from results
            del clause["embedding"]
            results.append(clause)
            
        # Sort by similarity descending
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:limit]
    finally:
        conn.close()

def delete_document(doc_id: str):
    """Delete a document and all its clauses."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM tos_documents WHERE doc_id = ?", (doc_id,))
        cursor.execute("DELETE FROM tos_clauses WHERE doc_id = ?", (doc_id,))
        conn.commit()
    finally:
        conn.close()
