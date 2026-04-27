"""
Ingestion endpoints.

POST /api/v1/ingest/transcripts   – Load transcripts from Cosmos DB or local files → embed → index
POST /api/v1/ingest/press-release – Upload press release file → embed → index in AI Search
POST /api/v1/ingest/press-release/url – Fetch press release from URL → embed → index
POST /api/v1/index/create         – Create/update Azure AI Search index schema
"""
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse

from api.models import (
    IngestTranscriptsRequest,
    IngestTranscriptsResponse,
    IngestPressReleaseResponse,
    CreateIndexResponse,
)
from ingestion.press_release_loader import PressReleaseLoader
from ingestion.embedder import DocumentEmbedder
from retrieval.azure_search import AzureSearchClient

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Ingestion"])


# ---------------------------------------------------------------------------
# Index management
# ---------------------------------------------------------------------------

@router.post("/index/create", response_model=CreateIndexResponse)
async def create_search_index():
    """
    Create or update the Azure AI Search index with all required fields,
    including the vector field for embeddings.
    Call this once before ingesting any documents.
    """
    try:
        client = AzureSearchClient()
        client.create_or_update_index()
        settings_name = client._index_name
        return CreateIndexResponse(
            status="success",
            index_name=settings_name,
            message=f"Index '{settings_name}' created/updated successfully.",
        )
    except Exception as exc:
        logger.error("Failed to create index: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Transcript ingestion (local files)
# ---------------------------------------------------------------------------

@router.post("/ingest/transcripts", response_model=IngestTranscriptsResponse)
async def ingest_transcripts(request: IngestTranscriptsRequest):
    """
    Load Q1–Q3 2025 earnings call transcripts, chunk, embed, and upsert into Azure AI Search.

    Set **source** to:
    - `"cosmos"` (default) – reads from Azure Cosmos DB (all 14 companies)
    - `"local"` – reads from local files under TRANSCRIPTS_DIR

    Optionally filter by source_type, company_name, quarter, and year.
    """
    embedder = DocumentEmbedder()
    source = (request.source or "cosmos").lower().strip()

    try:
        if source == "cosmos":
            from ingestion.cosmos_loader import CosmosTranscriptLoader

            loader = CosmosTranscriptLoader()
            year_str = str(request.year) if request.year else "2025"

            if request.source_type == "own_company":
                docs = loader.load_own_company(year=year_str)
            elif request.source_type == "competitor":
                docs = loader.load_competitors(year=year_str)
            else:
                docs = loader.load_historical(year=year_str)

            no_docs_msg = "No transcripts found in Cosmos DB matching the filters."

        else:
            # local
            from ingestion.local_transcript_loader import LocalTranscriptLoader

            loader = LocalTranscriptLoader(
                transcripts_dir=request.transcripts_dir or None
            )
            if request.quarter and request.year:
                docs = loader.load_by_quarter(
                    quarter=request.quarter,
                    year=request.year,
                    source_type=request.source_type,
                )
            elif request.source_type == "own_company":
                docs = loader.load_own_company(request.company_name)
            elif request.source_type == "competitor":
                docs = loader.load_competitors()
            else:
                docs = loader.load_all()

            no_docs_msg = "No transcript files found matching the filters."

        if not docs:
            return IngestTranscriptsResponse(
                status="success",
                transcripts_loaded=0,
                chunks_indexed=0,
                qa_pairs_indexed=0,
                message=no_docs_msg,
            )

        # Embed full document chunks
        chunks_indexed = embedder.embed_and_index_transcripts(docs)

        # Optionally extract and index Q&A pairs separately
        qa_pairs_indexed = 0
        if request.extract_qa_pairs:
            all_pairs = []
            for doc in docs:
                pairs = loader.extract_qa_pairs(doc)
                all_pairs.extend(pairs)
            if all_pairs:
                qa_pairs_indexed = embedder.embed_qa_pairs(all_pairs)

        return IngestTranscriptsResponse(
            status="success",
            transcripts_loaded=len(docs),
            chunks_indexed=chunks_indexed,
            qa_pairs_indexed=qa_pairs_indexed,
            message=(
                f"Successfully ingested {len(docs)} transcript(s) from {source} → "
                f"{chunks_indexed} chunks + {qa_pairs_indexed} Q&A pairs indexed."
            ),
        )

    except FileNotFoundError as exc:
        logger.error("Transcript directory not found: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Transcript ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Press release ingestion
# ---------------------------------------------------------------------------

@router.post("/ingest/press-release", response_model=IngestPressReleaseResponse)
async def ingest_press_release(
    file: UploadFile = File(..., description="Press release file (.txt, .md, .pdf, .docx)"),
    quarter: str = Query(..., description="Quarter, e.g. Q4"),
    year: int = Query(..., description="Year, e.g. 2025"),
):
    """
    Upload the Q4 2025 press release file, parse it, chunk it, generate
    embeddings, and upsert into Azure AI Search.

    Supported formats: .txt, .md, .pdf, .docx
    """
    try:
        suffix = Path(file.filename or "upload.txt").suffix.lower()
        allowed = {".txt", ".md", ".pdf", ".docx", ".doc"}
        if suffix not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
            )

        # Save upload to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        pr_loader = PressReleaseLoader()
        doc = pr_loader.load_from_file(tmp_path)
        doc.metadata["quarter"] = quarter
        doc.metadata["year"] = year

        embedder = DocumentEmbedder()
        chunks_indexed = embedder.embed_and_index_press_release(doc, quarter=quarter, year=year)

        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)

        return IngestPressReleaseResponse(
            status="success",
            chunks_indexed=chunks_indexed,
            message=f"Press release indexed: {chunks_indexed} chunks for {quarter} {year}.",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Press release ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Press release ingestion from URL
# ---------------------------------------------------------------------------

@router.post("/ingest/press-release/url", response_model=IngestPressReleaseResponse)
async def ingest_press_release_from_url(
    url: str = Query(..., description="Public URL of the press release page (e.g. BusinessWire)"),
    quarter: str = Query(..., description="Quarter, e.g. Q4"),
    year: int = Query(..., description="Year, e.g. 2025"),
):
    """
    Fetch the Q4 press release from a public URL, parse the HTML into clean text,
    chunk, embed, and upsert into Azure AI Search.

    Useful when the press release is published on BusinessWire or a similar news
    wire service and you do not have a local copy.
    """
    try:
        pr_loader = PressReleaseLoader()
        doc = pr_loader.load_from_url(url, quarter=quarter, year=year)

        embedder = DocumentEmbedder()
        chunks_indexed = embedder.embed_and_index_press_release(doc, quarter=quarter, year=year)

        return IngestPressReleaseResponse(
            status="success",
            chunks_indexed=chunks_indexed,
            message=(
                f"Press release fetched from URL and indexed: "
                f"{chunks_indexed} chunks for {quarter} {year}.  "
                f"Content length: {len(doc.page_content):,} chars."
            ),
        )

    except RuntimeError as exc:
        # HTTP / network errors from load_from_url
        logger.error("Press release URL fetch failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        logger.error("Press release URL ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
