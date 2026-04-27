"""
Pydantic request / response models for the FastAPI endpoints.
"""
from typing import Any, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

class IngestTranscriptsRequest(BaseModel):
    """Request to ingest Q1–Q3 2025 transcripts into Azure AI Search."""
    source: str = Field(
        default="cosmos",
        description=(
            "Where to load transcripts from. "
            "'cosmos' = Azure Cosmos DB (recommended); "
            "'local' = local files on disk under TRANSCRIPTS_DIR."
        ),
        examples=["cosmos", "local"],
    )
    transcripts_dir: Optional[str] = Field(
        default=None,
        description=(
            "[local only] Override the TRANSCRIPTS_DIR setting. Must contain 'own_company/' and "
            "'competitors/' subfolders with files named <Company>_<Q>_<Year>.<ext>."
        ),
    )
    source_type: Optional[str] = Field(
        default=None,
        description="Filter by source type: 'own_company' | 'competitor' | None (all)",
        examples=["own_company", "competitor"],
    )
    company_name: Optional[str] = Field(
        default=None,
        description="Filter by specific company name (local only, optional).",
    )
    quarter: Optional[str] = Field(
        default=None,
        description="Filter by quarter, e.g. 'Q1' (optional).",
    )
    year: Optional[int] = Field(
        default=None,
        description="Filter by year, e.g. 2025 (optional).",
    )
    extract_qa_pairs: bool = Field(
        default=True,
        description="If True, extract and index individual Q&A pairs in addition to full chunks.",
    )


class IngestTranscriptsResponse(BaseModel):
    status: str
    transcripts_loaded: int
    chunks_indexed: int
    qa_pairs_indexed: int
    message: str


class IngestPressReleaseResponse(BaseModel):
    status: str
    chunks_indexed: int
    message: str


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class PredictQuestionsRequest(BaseModel):
    """Request to predict analyst questions for an upcoming earnings call."""
    press_release_text: Optional[str] = Field(
        default=None,
        description=(
            "Raw press release text. Provide this, press_release_url, "
            "or upload a file via the /upload endpoint."
        ),
    )
    press_release_url: Optional[str] = Field(
        default=None,
        description=(
            "Public URL of the press release page (e.g. BusinessWire). "
            "The server will fetch and parse it. "
            "Provide this or press_release_text (not both)."
        ),
        examples=["https://www.businesswire.com/news/home/20260203538624/en/pep-Reports-Fourth-Quarter-and-Full-year-2025-Results-Provides-2026-Guidance"],
    )
    company_name: str = Field(
        description="Name of the company.",
        examples=["pep"],
    )
    quarter: str = Field(
        description="Upcoming earnings call quarter, e.g. 'Q4'.",
        examples=["Q4"],
    )
    year: int = Field(
        description="Year of the upcoming earnings call.",
        examples=[2025],
    )


class PredictedQuestion(BaseModel):
    question: str
    rationale: str
    topic_area: str
    predicted_firm: str = "Multiple Firms"   # v4 NEW: which analyst firm is likely to ask this
    analyst_firm_type: str
    confidence: str
    supporting_evidence: list[str] = []
    is_delta_triggered: bool = False          # v4 NEW: triggered by a quarter-over-quarter delta
    refinement_iteration: int = 0


class PressReleaseAnalysis(BaseModel):
    key_topics: list[str] = []
    financial_metrics: list[str] = []
    notable_changes: list[str] = []
    concerns: list[str] = []


class PressReleaseDelta(BaseModel):
    """v4 NEW: Changes detected between Q4 and prior quarter press releases."""
    new_metrics: list[str] = []
    significantly_changed: list[str] = []
    omitted_topics: list[str] = []
    language_shifts: list[str] = []
    analyst_probe_areas: list[str] = []
    delta_summary: str = ""


class PredictQuestionsResponse(BaseModel):
    status: str
    company_name: str
    quarter: str
    year: int
    total_questions: int
    predicted_questions: list[PredictedQuestion]
    press_release_analysis: PressReleaseAnalysis
    press_release_delta: Optional[PressReleaseDelta] = None   # v4 NEW
    analyst_firm_profiles: dict[str, Any] = {}                # v4 NEW
    patterns: list[str] = []
    hot_topics: list[str] = []
    historical_questions_retrieved: int = 0
    competitor_questions_retrieved: int = 0
    node_errors: list[str] = []


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------

class CreateIndexResponse(BaseModel):
    status: str
    index_name: str
    message: str


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]
