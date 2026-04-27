"""
Earnings Call Question Predictor v4 – FastAPI Application Entry Point

v4 improvements:
  - Parallel graph: analyze_press_release + compare_press_releases run concurrently
  - Parallel graph: retrieve_historical + retrieve_competitor run concurrently
  - Delta analysis: compares Q4 PR against Q1-Q3 PRs to surface analyst probe areas
  - Analyst firm profiles: builds per-firm question patterns from historical data
  - Per-firm predictions: questions attributed to specific analyst firms
  - Deduplication: semantic dedup removes near-duplicate questions before output

Start the server:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Swagger UI:  http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config.settings import get_settings
from api.routes.ingest import router as ingest_router
from api.routes.predict import router as predict_router
from api.models import HealthResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown hooks
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Earnings Call Question Predictor v4 starting up ===")
    logger.info("Company          : %s (%s)", settings.COMPANY_NAME, settings.COMPANY_TICKER)
    logger.info("Azure OpenAI     : %s", settings.AZURE_OPENAI_ENDPOINT)
    logger.info("Azure Search     : %s", settings.AZURE_SEARCH_ENDPOINT)
    logger.info("Cosmos DB        : %s  db=%s  container=%s",
                settings.COSMOS_DB_URL or "(not configured)",
                settings.COSMOS_DB_DATABASE_NAME,
                settings.COSMOS_DB_CONTAINER_NAME)
    logger.info("Press release URL: %s", settings.PRESS_RELEASE_URL or "(not configured)")
    logger.info("Transcripts dir  : %s", Path(settings.TRANSCRIPTS_DIR).resolve())
    logger.info("Press releases   : %s", Path(settings.PRESS_RELEASES_DIR).resolve())
    logger.info("Historical PRs   : %s (v4 delta analysis)",
                Path(settings.HISTORICAL_PRESS_RELEASES_DIR).resolve())
    yield
    logger.info("=== Earnings Call Question Predictor shutting down ===")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Earnings Call Question Predictor",
    description=(
        "Agentic RAG application that predicts analyst questions for upcoming earnings calls. "
        "Uses Azure OpenAI (GPT-4o + text-embedding-3-large), Azure AI Search, "
        "Azure Cosmos DB (Q1–Q3 2025 transcripts for 14 companies), "
        "and LangGraph to deliver ranked, evidence-backed predictions. "
        "The Q4 2025 ADM press release is fetched directly from BusinessWire."
    ),
    version="4.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS – restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(ingest_router)
app.include_router(predict_router)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Check connectivity to Azure OpenAI and Azure AI Search,
    and verify the local transcripts directory exists.
    """
    services: dict[str, str] = {}

    # Azure OpenAI
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            api_key=settings.AZURE_OPENAI_API_KEY,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )
        client.models.list()
        services["azure_openai"] = "ok"
    except Exception as exc:
        services["azure_openai"] = f"error: {exc}"

    # Azure AI Search
    try:
        from azure.search.documents.indexes import SearchIndexClient
        from azure.core.credentials import AzureKeyCredential
        idx_client = SearchIndexClient(
            endpoint=settings.AZURE_SEARCH_ENDPOINT,
            credential=AzureKeyCredential(settings.AZURE_SEARCH_API_KEY),
        )
        list(idx_client.list_index_names())
        services["azure_search"] = "ok"
    except Exception as exc:
        services["azure_search"] = f"error: {exc}"

    # Cosmos DB connectivity
    try:
        if not settings.COSMOS_DB_URL or not settings.COSMOS_DB_PRIMARY_KEY:
            services["cosmos_db"] = "not configured"
        else:
            from azure.cosmos import CosmosClient
            cosmos_client = CosmosClient(
                url=settings.COSMOS_DB_URL,
                credential=settings.COSMOS_DB_PRIMARY_KEY,
            )
            db = cosmos_client.get_database_client(settings.COSMOS_DB_DATABASE_NAME)
            container = db.get_container_client(settings.COSMOS_DB_CONTAINER_NAME)
            # Lightweight check: count documents for current year
            items = list(container.query_items(
                query="SELECT VALUE COUNT(1) FROM c WHERE c.year = '2025'",
                enable_cross_partition_query=True,
            ))
            count = items[0] if items else 0
            services["cosmos_db"] = f"ok ({count} documents for year 2025)"
    except Exception as exc:
        services["cosmos_db"] = f"error: {exc}"

    # Local transcripts directory
    try:
        transcripts_root = Path(settings.TRANSCRIPTS_DIR)
        if not transcripts_root.exists():
            services["local_transcripts"] = f"directory not found: {transcripts_root}"
        else:
            own = list((transcripts_root / "own_company").glob("*")) if (transcripts_root / "own_company").exists() else []
            comp = list((transcripts_root / "competitors").glob("*")) if (transcripts_root / "competitors").exists() else []
            services["local_transcripts"] = (
                f"ok ({len(own)} own-company file(s), {len(comp)} competitor file(s))"
            )
    except Exception as exc:
        services["local_transcripts"] = f"error: {exc}"

    overall = (
        "healthy"
        if all(v.startswith("ok") for v in services.values())
        else "degraded"
    )
    return HealthResponse(status=overall, version="2.0.0", services=services)


@app.get("/", tags=["Root"])
async def root():
    return {"message": "Earnings Call Question Predictor API. Visit /docs for full API reference."}
