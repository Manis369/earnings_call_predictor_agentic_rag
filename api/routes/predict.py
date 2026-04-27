"""
Prediction endpoints.

POST /api/v1/predict/questions          – Run full pipeline with press release text in body
POST /api/v1/predict/questions/upload   – Run full pipeline with uploaded press release file
"""
import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Query

from api.models import (
    PredictQuestionsRequest,
    PredictQuestionsResponse,
    PredictedQuestion,
    PressReleaseAnalysis,
    PressReleaseDelta,
)
from agents.graph import run_prediction_pipeline
from ingestion.press_release_loader import PressReleaseLoader

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/predict", tags=["Prediction"])


def _load_historical_press_releases(
    company: str = "pep",
    current_quarter: str = "Q4",
) -> list[dict]:
    """
    v4: Load historical press releases (Q1-Q3) for delta analysis and PR→Q pattern learning.

    Strategy (URL-first, local-file fallback):
      1. Read URL config from data/press_releases/pr_urls.json (path set in .env).
         For each quarter that has a URL, fetch the press release from that URL.
         Skips the current_quarter so we never load Q4 as historical.
      2. For any quarter NOT found via URL, fall back to local files in
         HISTORICAL_PRESS_RELEASES_DIR (e.g. data/press_releases/historical/).

    Returns:
        List of {"quarter": "Q1", "year": 2025, "text": "..."} dicts, sorted by quarter.

    NOTE — Company vs Analyst Firm:
        'company' here refers to the earnings-call company (e.g. "pep"), NOT an analyst
        firm.  Analyst firms (Goldman Sachs, JPMorgan etc.) ask questions at the call;
        companies (pep) publish the press releases.
    """
    import re
    from ingestion.press_release_loader import PressReleaseLoader
    from ingestion.pr_url_config import PressReleaseURLConfig
    from config.settings import get_settings

    settings = get_settings()
    loader = PressReleaseLoader()
    url_cfg = PressReleaseURLConfig.load()
    results: list[dict] = []
    loaded_quarters: set[str] = set()   # track which (Q_YEAR) already loaded

    # ── Step 1: load from URLs ────────────────────────────────────────────────
    url_entries = url_cfg.get_own_company_urls(
        company=company,
        exclude_quarter=current_quarter,
    )
    for quarter_label, year_val, url in url_entries:
        key = f"{quarter_label}_{year_val}"
        if "REPLACE_WITH" in url or not url.strip():
            logger.debug("Skipping placeholder URL for %s %s %d", company, quarter_label, year_val)
            continue
        try:
            doc = loader.load_from_url(url, quarter=quarter_label, year=year_val)
            results.append({"quarter": quarter_label, "year": year_val, "text": doc.page_content})
            loaded_quarters.add(key)
            logger.info(
                "Loaded historical PR from URL: %s %s %d (chars=%d)",
                company, quarter_label, year_val, len(doc.page_content),
            )
        except Exception as exc:
            logger.warning(
                "Failed to fetch PR from URL for %s %s %d: %s — will try local file.",
                company, quarter_label, year_val, exc,
            )

    # ── Step 2: fallback to local files for any quarters not loaded from URL ──
    hist_dir = Path(settings.HISTORICAL_PRESS_RELEASES_DIR)
    if hist_dir.exists():
        pattern = re.compile(r"(Q[1-4])_(\d{4})", re.IGNORECASE)
        for f in sorted(hist_dir.glob("*")):
            if f.suffix.lower() not in (".pdf", ".txt", ".md", ".docx"):
                continue
            m = pattern.search(f.stem)
            if not m:
                logger.warning("Skipping historical PR file with unexpected name: %s", f.name)
                continue
            quarter_label = m.group(1).upper()
            year_val = int(m.group(2))
            if quarter_label.upper() == current_quarter.upper():
                continue  # never load current quarter as historical
            key = f"{quarter_label}_{year_val}"
            if key in loaded_quarters:
                continue  # already loaded from URL
            try:
                doc = loader.load_from_file(f)
                results.append({"quarter": quarter_label, "year": year_val, "text": doc.page_content})
                loaded_quarters.add(key)
                logger.info("Loaded historical PR from local file: %s (%s %d)", f.name, quarter_label, year_val)
            except Exception as exc:
                logger.warning("Failed to load historical PR file %s: %s", f.name, exc)
    elif not results:
        logger.info(
            "No historical press releases loaded. "
            "Populate data/press_releases/pr_urls.json with Q1-Q3 URLs "
            "or place files in %s for delta analysis and PR→Q pattern learning.",
            hist_dir,
        )

    results.sort(key=lambda x: (x["year"], x["quarter"]))
    logger.info(
        "Historical press releases loaded: %d quarters %s",
        len(results),
        [(r["quarter"], r["year"]) for r in results],
    )
    return results


def _load_current_press_release_from_url_config(
    company: str = "pep",
    quarter: str = "Q4",
    year: int = 2025,
) -> Optional[str]:
    """
    Attempt to load the Q4 (current quarter) press release text from the URL config.

    Returns the text string if found, or None if no URL is configured or fetch fails.
    Falls back gracefully — caller decides what to do if None is returned.

    NOTE — Company vs Analyst Firm:
        'company' here is the earnings-call company (pep), not an analyst firm.
    """
    from ingestion.press_release_loader import PressReleaseLoader
    from ingestion.pr_url_config import PressReleaseURLConfig

    url_cfg = PressReleaseURLConfig.load()
    url = url_cfg.get_url(company=company, quarter=quarter, year=year, section="own_company")

    if not url or "REPLACE_WITH" in url:
        return None

    try:
        loader = PressReleaseLoader()
        doc = loader.load_from_url(url, quarter=quarter, year=year)
        logger.info(
            "Loaded Q%s %d PR from URL config for %s (chars=%d)",
            quarter, year, company, len(doc.page_content),
        )
        return doc.page_content
    except Exception as exc:
        logger.warning(
            "Failed to fetch current PR from URL config (%s %s %d): %s",
            company, quarter, year, exc,
        )
        return None


def _build_response(result: dict, company_name: str, quarter: str, year: int) -> PredictQuestionsResponse:
    """Helper to build a PredictQuestionsResponse from pipeline output (v4 updated)."""
    raw_questions = result.get("predicted_questions", [])
    questions = []
    for q in raw_questions:
        questions.append(
            PredictedQuestion(
                question=q.get("question", ""),
                rationale=q.get("rationale", ""),
                topic_area=q.get("topic_area", "General"),
                predicted_firm=q.get("predicted_firm", "Multiple Firms"),   # v4
                analyst_firm_type=q.get("analyst_firm_type", "Sell-side"),
                confidence=q.get("confidence", "Medium"),
                supporting_evidence=q.get("supporting_evidence", []),
                is_delta_triggered=q.get("is_delta_triggered", False),       # v4
                refinement_iteration=q.get("refinement_iteration", 0),
            )
        )

    raw_analysis = result.get("press_release_analysis") or {}
    analysis = PressReleaseAnalysis(
        key_topics=raw_analysis.get("key_topics", []),
        financial_metrics=raw_analysis.get("financial_metrics", []),
        notable_changes=raw_analysis.get("notable_changes", []),
        concerns=raw_analysis.get("concerns", []),
    )

    # v4: build delta model if available
    raw_delta = result.get("press_release_delta")
    delta = None
    if raw_delta and raw_delta.get("analyst_probe_areas"):
        delta = PressReleaseDelta(
            new_metrics=raw_delta.get("new_metrics", []),
            significantly_changed=raw_delta.get("significantly_changed", []),
            omitted_topics=raw_delta.get("omitted_topics", []),
            language_shifts=raw_delta.get("language_shifts", []),
            analyst_probe_areas=raw_delta.get("analyst_probe_areas", []),
            delta_summary=raw_delta.get("delta_summary", ""),
        )

    return PredictQuestionsResponse(
        status="success" if questions else "partial",
        company_name=company_name,
        quarter=quarter,
        year=year,
        total_questions=len(questions),
        predicted_questions=questions,
        press_release_analysis=analysis,
        press_release_delta=delta,                                       # v4
        analyst_firm_profiles=result.get("analyst_firm_profiles", {}),  # v4
        patterns=result.get("patterns", []),
        hot_topics=result.get("hot_topics", []),
        historical_questions_retrieved=result.get("historical_questions_count", 0),
        competitor_questions_retrieved=result.get("competitor_questions_count", 0),
        node_errors=result.get("node_errors", []),
    )


@router.post("/questions", response_model=PredictQuestionsResponse)
async def predict_questions(request: PredictQuestionsRequest):
    """
    Run the full Agentic RAG pipeline to predict analyst questions for the
    upcoming earnings call.

    Supply the press release as **plain text** (`press_release_text`) OR as
    a **public URL** (`press_release_url`; the server fetches and parses it).
    The pipeline will:
      1. Analyse the press release with GPT-4o
      2. Retrieve similar historical Q&A from own company transcripts (Cosmos DB)
      3. Retrieve industry questions from competitor transcripts
      4. Identify recurring patterns
      5. Synthesise ranked predicted questions
    """
    # ── Resolve the Q4 press release text (priority order) ───────────────────
    # 1. Inline text in the request body
    # 2. URL explicitly provided in the request body
    # 3. URL from the pr_urls.json config file (own_company → company → Q4_year)
    # 4. Single PRESS_RELEASE_URL env var (legacy single-URL mode)
    pr_text = request.press_release_text

    if not pr_text and request.press_release_url:
        try:
            from ingestion.press_release_loader import PressReleaseLoader
            doc = PressReleaseLoader().load_from_url(
                request.press_release_url,
                quarter=request.quarter,
                year=request.year,
            )
            pr_text = doc.page_content
            logger.info(
                "Fetched press release from request URL | chars=%d | url=%s",
                len(pr_text), request.press_release_url,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch press release URL: {exc}")
        except Exception as exc:
            logger.error("Press release URL fetch failed: %s", exc)
            raise HTTPException(status_code=500, detail=str(exc))

    if not pr_text:
        # Try URL config for the current company/quarter/year
        pr_text = _load_current_press_release_from_url_config(
            company=request.company_name,
            quarter=request.quarter,
            year=request.year,
        )
        if pr_text:
            logger.info(
                "Loaded Q%s %d press release from URL config for %s.",
                request.quarter, request.year, request.company_name,
            )

    if not pr_text:
        # Last resort: legacy single PRESS_RELEASE_URL env var
        from config.settings import get_settings
        legacy_url = get_settings().PRESS_RELEASE_URL
        if legacy_url:
            try:
                from ingestion.press_release_loader import PressReleaseLoader
                doc = PressReleaseLoader().load_from_url(
                    legacy_url,
                    quarter=request.quarter,
                    year=request.year,
                )
                pr_text = doc.page_content
                logger.info(
                    "Loaded press release from legacy PRESS_RELEASE_URL env var | chars=%d",
                    len(pr_text),
                )
            except Exception as exc:
                logger.warning("Legacy PRESS_RELEASE_URL fetch failed: %s", exc)

    if not pr_text or not pr_text.strip():
        raise HTTPException(
            status_code=400,
            detail=(
                "No press release found. Provide one of: "
                "(a) press_release_text in body, "
                "(b) press_release_url in body, "
                "(c) own_company URL in data/press_releases/pr_urls.json, "
                "(d) PRESS_RELEASE_URL in .env."
            ),
        )

    try:
        # v4: load Q1-Q3 historical press releases (URL-first, local-file fallback)
        press_release_history = _load_historical_press_releases(
            company=request.company_name,
            current_quarter=request.quarter,
        )

        result = run_prediction_pipeline(
            press_release_text=pr_text,
            company_name=request.company_name,
            quarter=request.quarter,
            year=request.year,
            press_release_history=press_release_history,
        )
        return _build_response(result, request.company_name, request.quarter, request.year)

    except Exception as exc:
        logger.error("Prediction pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/questions/upload", response_model=PredictQuestionsResponse)
async def predict_questions_from_file(
    file: UploadFile = File(..., description="Press release file (.txt, .md, .pdf, .docx)"),
    company_name: str = Query(..., description="Company name, e.g. 'ACME Corp'"),
    quarter: str = Query(..., description="Quarter, e.g. 'Q4'"),
    year: int = Query(..., description="Year, e.g. 2025"),
):
    """
    Same as POST /questions but accepts a file upload instead of raw text.
    Upload the press release as a .txt, .md, .pdf, or .docx file.
    """
    suffix = Path(file.filename or "upload.txt").suffix.lower()
    allowed = {".txt", ".md", ".pdf", ".docx", ".doc"}
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        pr_loader = PressReleaseLoader()
        doc = pr_loader.load_from_file(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)

        # v4: load Q1-Q3 historical press releases (URL-first, local-file fallback)
        press_release_history = _load_historical_press_releases(
            company=company_name,
            current_quarter=quarter,
        )

        result = run_prediction_pipeline(
            press_release_text=doc.page_content,
            company_name=company_name,
            quarter=quarter,
            year=year,
            press_release_history=press_release_history,
        )
        return _build_response(result, company_name, quarter, year)

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Prediction pipeline (file upload) failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
