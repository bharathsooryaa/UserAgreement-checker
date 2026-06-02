from typing import Optional
from pydantic import BaseModel, Field

# Input schemas for LangChain StructuredTools

class TOSIngestInput(BaseModel):
    source: str = Field(
        description="URL of the Terms of Service webpage or local path to a PDF file."
    )
    title: Optional[str] = Field(
        default=None,
        description="Optional human-readable name/title for the document (e.g. 'Spotify TOS 2026')."
    )

class TOSQueryInput(BaseModel):
    doc_id: str = Field(
        description="The unique document identifier returned during ingestion."
    )
    question: str = Field(
        description="The plain English question to ask about the TOS document."
    )

class TOSFlagInput(BaseModel):
    doc_id: str = Field(
        description="The unique document identifier of the TOS to scan."
    )

class TOSScoreInput(BaseModel):
    doc_id: str = Field(
        description="The unique document identifier of the TOS to score."
    )

class TOSDiffInput(BaseModel):
    doc_id_v1: str = Field(
        description="Document identifier for the older version of the Terms of Service."
    )
    doc_id_v2: str = Field(
        description="Document identifier for the newer version of the Terms of Service."
    )

class TOSReportInput(BaseModel):
    doc_id: str = Field(
        description="The unique document identifier of the TOS to generate an audit report for."
    )

# Structured Output Schemas for LLM responses

class ClauseRiskClassification(BaseModel):
    risk_level: str = Field(
        description="The classified risk level. Must be 'red' (high risk), 'yellow' (moderate risk), or 'green' (neutral/friendly)."
    )
    reason: str = Field(
        description="A short, one-sentence legal explanation of why this clause was classified this way."
    )
    user_impact: str = Field(
        description="A clear, plain-English explanation of how this clause affects a normal non-lawyer user."
    )
