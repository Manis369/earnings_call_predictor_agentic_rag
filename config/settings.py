"""
Application configuration using pydantic-settings.
All settings are loaded from environment variables / .env file.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Azure OpenAI
    # ------------------------------------------------------------------
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_API_VERSION: str = "2024-08-01-preview"
    AZURE_OPENAI_CHAT_DEPLOYMENT: str = "gpt-4o"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = "text-embedding-3-large"

    # ------------------------------------------------------------------
    # Azure Cosmos DB
    # Stores Q1–Q3 2025 earnings call transcripts for all companies.
    # Required when using --source cosmos in the CLI or the Cosmos
    # ingestion API endpoint.
    # ------------------------------------------------------------------
    COSMOS_DB_URL: str = ""
    COSMOS_DB_PRIMARY_KEY: str = ""
    COSMOS_DB_DATABASE_NAME: str = ""
    COSMOS_DB_CONTAINER_NAME: str = ""

    # ------------------------------------------------------------------
    # Company identification
    # COMPANY_TICKER is used by CosmosTranscriptLoader to distinguish
    # own-company transcripts from competitor transcripts.
    # ------------------------------------------------------------------
    COMPANY_TICKER: str = "pep"

    # ------------------------------------------------------------------
    # Local file paths (used when --source local is selected)
    # Transcripts directory must contain two subdirectories:
    #   own_company/   – your company's past earnings call transcripts
    #   competitors/   – competitor earnings call transcripts
    # Files should be named:  <CompanyName>_<Quarter>_<Year>.<ext>
    #   e.g.  Acme_Q1_2025.pdf, Acme_Q2_2025.pdf, Acme_Q3_2025.pdf
    # Supported formats: .txt  .md  .pdf  .docx
    # ------------------------------------------------------------------
    TRANSCRIPTS_DIR: str = "data/transcripts"

    # Press release directory for the current quarter (Q4 2025).
    # Place your press release file here; it is loaded at prediction time.
    PRESS_RELEASES_DIR: str = "data/press_releases"

    # Explicit press release file path (overrides discovery from PRESS_RELEASES_DIR
    # when set).  Example: "data/press_releases/pep_Q4_press_release.pdf"
    PRESS_RELEASE_FILE: str = ""

    # v4 NEW: Directory containing historical press releases (Q1-Q3) for delta analysis.
    # Place files named: <TICKER>_<Quarter>_press_release.pdf
    # e.g.  pep_Q1_press_release.pdf, pep_Q2_press_release.pdf, pep_Q3_press_release.pdf
    # When this directory is populated, the compare_press_releases node runs a delta analysis
    # that significantly improves prediction quality by identifying what changed quarter-over-quarter.
    HISTORICAL_PRESS_RELEASES_DIR: str = "data/press_releases/historical"

    # Ground truth transcript directory.
    # The CLI auto-discovers a matching file here when --ground-truth is omitted.
    # Convention: <TICKER>_Q<N>_<YEAR>.pdf  e.g. pep_Q4_2025.pdf
    GROUND_TRUTH_DIR: str = "data/ground_truth"

    # ------------------------------------------------------------------
    # Press release URL (optional — single URL for Q4 PR override)
    # When set, the CLI / API can fetch the Q4 press release directly
    # from a public URL (e.g. BusinessWire) instead of a local file.
    # Supports both direct PDF links and HTML press release pages.
    # ------------------------------------------------------------------
    PRESS_RELEASE_URL: str = "https://www.businesswire.com/news/home/20260203538624/en/pep-Reports-Fourth-Quarter-and-Full-year-2025-Results-Provides-2026-Guidance"

    # ------------------------------------------------------------------
    # Press Release URL Config (v4 — multi-company, multi-quarter)
    # Path to a JSON file mapping (company → quarter_year → URL) for all
    # press releases across all companies and quarters.
    #
    # The file is referenced from .env via PR_URLS_CONFIG_PATH.
    # Supports both direct PDF links and HTML press release pages per URL.
    #
    # Format of data/press_releases/pr_urls.json:
    #   {
    #     "own_company": {
    #       "pep": {
    #         "Q1_2025": "https://...",   ← HTML page or direct .pdf link
    #         "Q2_2025": "https://...",
    #         "Q3_2025": "https://...",
    #         "Q4_2025": "https://..."    ← used as the prediction input
    #       }
    #     },
    #     "competitors": {
    #       "Bunge":    { "Q1_2025": "...", "Q2_2025": "...", "Q3_2025": "..." },
    #       "Hershey":  { ... },
    #       "Pepsi":    { ... }
    #     }
    #   }
    # ------------------------------------------------------------------
    PR_URLS_CONFIG_PATH: str = "data/press_releases/pr_urls.json"

    # ------------------------------------------------------------------
    # Azure Document Intelligence
    # Required for PDFs created by "Print to PDF" drivers or any PDF where
    # text is stored as vector paths (pypdf returns empty strings for these).
    # Uses the prebuilt-read model to OCR and return clean paragraph text.
    # If left empty, the loaders fall back to pypdf (works only for
    # digitally-typed PDFs with embedded text objects).
    # ------------------------------------------------------------------
    AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT: str = ""
    AZURE_DOCUMENT_INTELLIGENCE_KEY: str = ""

    # ------------------------------------------------------------------
    # Azure AI Search
    # ------------------------------------------------------------------
    AZURE_SEARCH_ENDPOINT: str
    AZURE_SEARCH_API_KEY: str
    AZURE_SEARCH_INDEX_NAME: str = "earnings-transcripts"

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    LOG_LEVEL: str = "INFO"
    MAX_PREDICTED_QUESTIONS: int = 20
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RESULTS: int = 15
    COMPANY_NAME: str = "MyCompany"


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
