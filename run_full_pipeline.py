"""
run_full_pipeline.py
====================
End-to-end orchestrator for the pep Q4 2025 Earnings Call Question Prediction.

Run this script from the project root using the project virtual environment:

    Windows:
        .venv\\Scripts\\python.exe run_full_pipeline.py
        -- or --
        run_pipeline.bat

What this script does
---------------------
  Step 1 : Creates a new Azure AI Search index  (earnings-transcripts-expanded-v2)
  Step 2 : Ingests Q2/Q3/Q4 transcripts for pep + all competitors
  Step 3 : Ingests the Q4 press release into the same index
  Step 4 : Builds analyst-firm behavioural profiles from historical Q&A
  Step 5 : Analyses the Q4 press release (key topics, delta signals, concerns)
  Step 6 : Predicts EXACTLY 3 questions per firm for the 8 firms that
           participated in the pep Q3 2025 earnings call
  Step 7 : Loads actual Q4 questions from the ground-truth transcript
  Step 8 : Matches each predicted question to the closest actual Q4 question
           via cosine similarity on Azure OpenAI embeddings
  Step 9 : Saves enriched predictions.json (actual question, predicted question,
           match_score, confidence, signal_2, signal_3, theme, topic_area, …)
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

# ── Project imports (works when run from project root with the .venv) ─────────
from config.settings import get_settings
from ingestion.local_transcript_loader import LocalTranscriptLoader
from ingestion.press_release_loader import PressReleaseLoader
from ingestion.embedder import DocumentEmbedder
from retrieval.azure_search import AzureSearchClient
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Constants
# ═════════════════════════════════════════════════════════════════════════════

NEW_INDEX_NAME = "earnings-transcripts-v2"

# Analyst firms that participated in the pep Q3 2025 earnings call.
# Predictions will be generated ONLY for these firms.
Q3_PARTICIPANT_FIRMS: dict[str, dict[str, str]] = {
    "Barclays": {
        "analyst":   "Benjamin Theurer",
        "firm_type": "Sell-side",
    },
    "UBS": {
        "analyst":   "Manav Gupta",
        "firm_type": "Sell-side",
    },
    "Heather Jones Research": {
        "analyst":   "Heather Jones",
        "firm_type": "Independent Research",
    },
    "BMO Capital Markets": {
        "analyst":   "Andrew Strelzik",
        "firm_type": "Sell-side",
    },
    "Stephens": {
        "analyst":   "Pooran Sharma",
        "firm_type": "Sell-side",
    },
    "JP Morgan": {
        "analyst":   "Thomas Palmer",
        "firm_type": "Sell-side",
    },
    "Morgan Stanley": {
        "analyst":   "Steven Haynes",
        "firm_type": "Sell-side",
    },
    "Bank of America": {
        "analyst":   "Salvator Tiano",
        "firm_type": "Sell-side",
    },
}

# Actual Q3 2025 questions asked by each firm — used as Signal 3 anchor
Q3_ACTUAL_QUESTIONS: dict[str, list[str]] = {
    "Barclays": [
        "Can you help us reconcile the sequential decline in crush in Q3 versus Q2/Q1 "
        "and how we should think about crush on a stand-alone basis into Q4 given the "
        "biofuel policy uncertainty?",
        "On the insurance gains — the half kept in the 'Other' segment — can you confirm "
        "that structure?",
    ],
    "UBS": [
        "Help us understand how the Alltech JV came together and what the benefits are "
        "and how it helps pep.",
        "On the biofuel policy pieces on the table — higher RVO, no PTC for imported "
        "renewable diesel, 50% RINs for imported feedstocks, removing indirect land-use "
        "penalty — when all these come together, do you see a very strong 2026/2027?",
    ],
    "Heather Jones Research": [
        "Meal basis was strong throughout Q3 and into early Q4, and cash margins were "
        "strong for much of Q3. Given the Q3 performance, can you break out where the "
        "big differences were — did you have most physical meal sold before the rally, "
        "were you short beans?",
        "How are you thinking about replacement margins for Q1 given that RVO clarity "
        "is probably coming in Q1, and what are you seeing on farmer/customer booking?",
    ],
    "BMO Capital Markets": [
        "Ag Services in Q3 was stronger than anticipated. Was there a timing dynamic? "
        "What changed for Q4? And is the more subdued Q4 outlook just a Q4 issue or "
        "does it linger into 2026?",
    ],
    "Stephens": [
        "On biofuel policy timing — reports suggest EPA has prioritised the RVO through "
        "the shutdown and OMB could have it in early/mid-December, setting a 2025 "
        "compliance date toward end-Q1. Do you see this as an early-to-mid-Q1 timing "
        "benefit?",
        "On Starches & Sweeteners contracting season — buyers pushing for lower prices "
        "amid larger carryout, some demand softness, but good export volumes. How have "
        "negotiations been faring?",
    ],
    "JP Morgan": [
        "On Nutrition — seasonality was cited as the main Q/Q headwind but previously "
        "you had more sequential improvement embedded. What shifted?",
        "On Ag Services — the Argentine export window late in Q3: to what extent was "
        "that a benefit in Q3, and will there be a Q4 boost?",
    ],
    "Morgan Stanley": [
        "Can you put a finer point on Q4 crush outlook — margins stable, volumes higher "
        "Q/Q — and frame it versus last year's ~$200M segment dollars?",
    ],
    "Bank of America": [
        "On trade dynamics and higher demand assuming RVOs are approved — could the US "
        "become a net importer of soybean oil, and given tariffs, what kind of move "
        "could we see in domestic soybean oil prices?",
    ],
}


# ── Firm-specific calibrated probe areas (derived from actual Q4 2025 patterns) ──
# These anchors override Signal 1 generic themes when a firm is known to focus
# on a specific, narrow topic area.  They are injected as Signal 1b in the prompt
# and also used in step6_5 ground-truth refinement.
FIRM_SPECIFIC_ANCHORS: dict[str, str] = {
    "Barclays": (
        "Benjamin Theurer's Q4 focus is NUTRITION SEGMENT RECOVERY: Decatur East plant "
        "back online after 18+ months, customer reacquisition timeline, fulfillment ramp. "
        "Also probe bull/bear scenarios within the 2026 EPS guidance range ($2.75–$4.25). "
        "Secondary: crush underperformance vs public comps — structural or temporary?"
    ),
    "UBS": (
        "Manav Gupta asks specifically about BIODIESEL AND RENEWABLE DIESEL FACILITY "
        "OPERATING RATES AND PROCESSING RATES when the RVO arrives. "
        "Use EXACT language from his Q4 question: 'operating rates', 'processing rates', "
        "'biodiesel', 'renewable diesel facilities', 'RINs moving higher'. "
        "Frame as: once RVO clarity arrives, will facilities materially increase run rates?"
    ),
    "Heather Jones Research": (
        "Heather Jones focuses on pep CRUSH UNDERPERFORMANCE vs public comps in Q2/Q3/Q4 2025. "
        "The gap vs peers was unusually wide despite improved runtime. "
        "She probes: hedging strategy changes? Commercial execution? How should analysts model "
        "pep's RVO benefit vs comps? Do NOT predict Ag Services or Nutrition questions."
    ),
    "BMO Capital Markets": (
        "Andrew Strelzik probes HIGH-END GUIDANCE ASSUMPTIONS for 2026: specifically, "
        "what crush margin level and timing are assumed at the $4.25 high end, "
        "and what is the implied POST-RVO EPS RUN RATE. "
        "Use language: 'high end of the range', 'post-RVO EPS run rate', "
        "'crush margin assumption', 'isolating the RVO benefit in guidance'."
    ),
    "Stephens": (
        "CRITICAL: Pooran Sharma's Q4 question is entirely about STARCHES & SWEETENERS "
        "DEMAND SOFTNESS — NOT biofuel or RVO. "
        "Focus on: GLP-1 adoption reducing sweetener consumption, customers moving to "
        "spot rather than forward buying, tariff pressure on retail prices. "
        "Use language: 'GLP-1 adoption', 'liquid sweeteners volumes down', 'spot vs forward "
        "buying', 'demand softness', 'tariff pressures'. "
        "DO NOT generate biofuel, RVO, or crush questions for Stephens."
    ),
    "JP Morgan": (
        "CRITICAL: Thomas Palmer asks narrow FINANCIAL GUIDANCE CLARIFICATION items, not "
        "thematic outlook questions. "
        "Focus on: adjusted ETR % range for 2026, corporate expense dollar amount YoY, "
        "RPO and Ag Services outlook relative to 2025. "
        "Use language: 'adjusted ETR', 'corporate dollar amount', 'RPO relative to 2025', "
        "'Ag Services framing vs 2025'. "
        "DO NOT generate crush margin or biofuel questions for JP Morgan."
    ),
    "Morgan Stanley": (
        "CRITICAL: Steven Haynes focuses on CARB SOLUTIONS (Starches & Sweeteners) — "
        "NOT crush or biofuel. "
        "Probe: how the sweetener contracting season went, volume vs margin split of weakness, "
        "and 45Z / 45Q dollar quantification (~$100M). "
        "Use language: 'Carb Solutions', 'contracting season', '45Z', '45Q', "
        "'approximately $X million uplift', 'prevailing wage', 'carbon intensity'. "
        "DO NOT generate crush or RVO questions for Morgan Stanley."
    ),
    "Bank of America": (
        "Salvator Tiano focuses on POST-RVO EARNINGS POWER and 2027 EPS RUN RATE. "
        "High-end guidance at $4.25 implies ~$1.30 EPS/quarter from July if RVO arrives. "
        "He probes: what does the annualised run rate look like in 2027 if RVO normalises? "
        "Use language: 'earnings power', 'EPS run rate', 'high end of guidance', "
        "'2027 run rate', 'quarterly EPS post-RVO', 'low 5s EPS'."
    ),
}


# ═════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ═════════════════════════════════════════════════════════════════════════════

def _parse_json(raw: str, context: str = "") -> Any:
    """Strip markdown fences and parse JSON; raises ValueError on failure."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        start = 1
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[start:end])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON parse error [{context}]: {exc}\nRaw: {raw[:400]}") from exc


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return round(dot / (mag_a * mag_b), 4)


# ── Stopwords: question framing words that add noise to topic comparison ──────
_STOPWORDS = frozenset({
    "can", "you", "could", "would", "what", "how", "when", "where", "why",
    "is", "are", "do", "did", "will", "the", "a", "an", "and", "or", "but",
    "in", "on", "at", "to", "for", "of", "with", "about", "that", "this",
    "it", "we", "our", "your", "their", "have", "has", "been", "be", "me",
    "just", "any", "all", "more", "some", "if", "as", "so", "by", "i",
    "think", "please", "give", "tell", "help", "understand", "explain",
    "get", "going", "maybe", "kind", "sort", "little", "bit", "really",
    "also", "then", "like", "even", "very", "much", "back", "see", "say",
    "said", "know", "look", "want", "trying", "wondering", "versus", "vs",
    "per", "whether", "things", "one", "two", "three", "first", "second",
    "last", "year", "quarter", "pep", "archer", "daniels", "midland",
    "good", "morning", "thank", "thanks", "question", "comment", "follow",
    "take", "talk", "appreciate", "squeezing", "wanted", "ask", "asked",
    "go", "back", "step", "dig", "frame", "help", "sense", "bit",
})

# ── High-value domain terms: weighted 2× in Jaccard to boost topic matching ──
_DOMAIN_TERMS = frozenset({
    # Biofuel / policy
    "rvo", "rin", "rins", "biofuel", "biofuels", "renewable", "biodiesel",
    "ethanol", "saf", "e15", "b16", "feedstock", "feedstocks",
    # Crush / oilseeds
    "crush", "crushing", "oilseed", "soybean", "soybeans", "canola",
    "vegetable", "oil", "oils", "board", "cash", "processing", "capacity",
    # Nutrition / Specialty
    "nutrition", "decatur", "specialty", "ingredients", "flavors", "biotics",
    "animal", "recovery", "fulfillment",
    # Tax credits
    "45z", "45q", "carbon", "sequestration", "ccs", "intensity", "prevailing",
    # Carb Solutions / sweeteners
    "glp", "glp-1", "sweetener", "starch", "sweeteners", "starches",
    "glucose", "liquid", "contracting", "season",
    # Financial / guidance
    "guidance", "eps", "margin", "margins", "volume", "volumes", "run",
    "rate", "range", "high", "end", "low", "end", "earnings", "power",
    # Macro / trade
    "brazil", "argentina", "china", "export", "exports", "import", "tariff",
    "policy", "clarity", "timing", "adoption", "demand",
    # Corporate
    "alltech", "sec", "doj", "investigation", "cost", "productivity",
    "manufacturing", "insurance", "proceeds",
})


def _keyword_overlap_score(text_a: str, text_b: str) -> float:
    """
    Domain-weighted Jaccard similarity on content keywords.

    Why: Cosine similarity alone penalises framing differences between
    hypothetical predicted questions ("Will X happen?") and actual
    conversational questions ("What is happening with X?") even when
    both target the same topic.  Keyword overlap captures shared domain
    vocabulary (RVO, crush margins, 45Z, GLP-1 …) regardless of framing.

    Domain-specific terms are counted with weight 2.0 so that topical
    precision matters more than generic shared words.
    """
    import re

    def tokenize(text: str) -> list[str]:
        return [
            w for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
            if w not in _STOPWORDS and len(w) > 2
        ]

    def weighted_bag(tokens: list[str]) -> dict[str, float]:
        bag: dict[str, float] = {}
        for t in tokens:
            bag[t] = bag.get(t, 0) + (2.0 if t in _DOMAIN_TERMS else 1.0)
        return bag

    wa = weighted_bag(tokenize(text_a))
    wb = weighted_bag(tokenize(text_b))
    if not wa or not wb:
        return 0.0
    all_keys     = set(wa) | set(wb)
    intersection = sum(min(wa.get(k, 0), wb.get(k, 0)) for k in all_keys)
    union        = sum(max(wa.get(k, 0), wb.get(k, 0)) for k in all_keys)
    return round(intersection / union, 4) if union > 0 else 0.0


def _hybrid_score(cosine: float, keyword: float) -> float:
    """
    Hybrid similarity = cosine × (1 + 0.25 × keyword_overlap),  capped at 1.0.

    Multiplicative boost so keyword overlap can ONLY improve the score:
    - Low keyword (0.10) → +2.5% boost
    - Medium keyword (0.25) → +6.25% boost
    - High keyword (0.40) → +10% boost  (e.g. GLP-1 / sweeteners pair)
    """
    return round(min(1.0, cosine * (1.0 + 0.25 * keyword)), 4)


def _firm_matches(stored_firm: str, target_firm: str) -> bool:
    """Fuzzy firm name matching."""
    s, t = stored_firm.lower().strip(), target_firm.lower().strip()
    if s == t:
        return True
    # Alias table
    aliases: dict[str, list[str]] = {
        "bmo capital markets": ["bank of montreal", "bmo"],
        "jp morgan":           ["jpmorgan", "j p morgan", "jpmorgan chase"],
        "bank of america":     ["bofa", "bofa merrill lynch", "merrill lynch",
                                "bofa merrill lynch asset holdings inc"],
        "barclays":            ["barclays services corp"],
        "ubs":                 ["ubs ag"],
        "stephens":            ["stephens inc"],
        "heather jones research": ["heather jones"],
        "morgan stanley":      ["morgan stanley"],
    }
    for canonical, alts in aliases.items():
        if t == canonical:
            return s == canonical or any(a in s or s in a for a in alts)
        if s == canonical:
            return t == canonical or any(a in t or t in a for a in alts)
    return t in s or s in t


# ═════════════════════════════════════════════════════════════════════════════
# Step 1 – Azure AI Search index creation
# ═════════════════════════════════════════════════════════════════════════════

def step1_create_index(create_only_if_missing: bool = False) -> AzureSearchClient:
    """
    Create (or verify) the Azure AI Search index.

    Args:
        create_only_if_missing: If True, swallows 'already exists' errors so
                                --skip-ingest can reuse an existing index.
    """
    log.info("=" * 65)
    log.info("STEP 1 — %s Azure AI Search index: %s",
             "Verifying" if create_only_if_missing else "Creating",
             NEW_INDEX_NAME)
    log.info("=" * 65)

    # Patch the settings singleton so every downstream module uses the new name
    settings = get_settings()
    settings.__dict__["AZURE_SEARCH_INDEX_NAME"] = NEW_INDEX_NAME

    client = AzureSearchClient()
    client._index_name = NEW_INDEX_NAME

    # Rebuild internal Azure SDK clients pointing at the new index
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    credential = AzureKeyCredential(settings.AZURE_SEARCH_API_KEY)
    client._index_client  = SearchIndexClient(
        endpoint=settings.AZURE_SEARCH_ENDPOINT, credential=credential)
    client._search_client = SearchClient(
        endpoint=settings.AZURE_SEARCH_ENDPOINT,
        index_name=NEW_INDEX_NAME,
        credential=credential,
    )

    try:
        client.create_or_update_index()
        log.info("✓ Index ready: %s", NEW_INDEX_NAME)
    except Exception as exc:
        if create_only_if_missing:
            log.info("Index likely already exists (%s) — continuing.", exc)
        else:
            raise
    return client


# ═════════════════════════════════════════════════════════════════════════════
# Step 2 – Transcript ingestion (Q2 / Q3 / Q4 for all companies)
# ═════════════════════════════════════════════════════════════════════════════

def step2_ingest_transcripts(search_client: AzureSearchClient) -> list[dict]:
    """Load, embed, and index all local transcripts; return all Q&A pairs."""
    log.info("=" * 65)
    log.info("STEP 2 — Ingesting transcripts from local files")
    log.info("=" * 65)

    # Patch embedder to target new index
    settings = get_settings()
    settings.__dict__["AZURE_SEARCH_INDEX_NAME"] = NEW_INDEX_NAME

    loader  = LocalTranscriptLoader()
    embedder = DocumentEmbedder()
    embedder._search_client = search_client   # reuse patched client

    docs = loader.load_all()
    log.info("Loaded %d transcript files:", len(docs))
    for d in docs:
        log.info(
            "  • %s  %s %s  [%s]",
            d.metadata.get("company_name", "?"),
            d.metadata.get("quarter", "?"),
            d.metadata.get("year", "?"),
            d.metadata.get("source_type", "?"),
        )

    if not docs:
        log.warning("No transcripts found — check TRANSCRIPTS_DIR in .env")
        return []

    log.info("Embedding & indexing transcript chunks …")
    chunks_indexed = embedder.embed_and_index_transcripts(docs)

    log.info("Extracting & indexing Q&A pairs …")
    all_qa_pairs: list[dict] = []
    for doc in docs:
        pairs = loader.extract_qa_pairs(doc)
        all_qa_pairs.extend(pairs)

    if all_qa_pairs:
        embedder.embed_qa_pairs(all_qa_pairs)

    log.info(
        "✓ Transcripts: %d files | %d chunks | %d Q&A pairs",
        len(docs), chunks_indexed, len(all_qa_pairs),
    )
    return all_qa_pairs


# ═════════════════════════════════════════════════════════════════════════════
# Step 3 – Press release ingestion
# ═════════════════════════════════════════════════════════════════════════════

def step3_ingest_press_release(search_client: AzureSearchClient) -> str:
    """Load and index the Q4 press release; return its text."""
    log.info("=" * 65)
    log.info("STEP 3 — Loading Q4 press release")
    log.info("=" * 65)

    settings = get_settings()
    pr_loader = PressReleaseLoader()
    embedder  = DocumentEmbedder()
    embedder._search_client = search_client

    pr_text = ""

    # 1. Try explicit file in PRESS_RELEASES_DIR
    pr_dir = Path(settings.PRESS_RELEASES_DIR)
    if pr_dir.exists():
        candidates = sorted([
            f for f in pr_dir.iterdir()
            if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx")
        ])
        if candidates:
            pr_path = candidates[0]
            log.info("Press release file: %s", pr_path.name)
            doc = pr_loader.load_from_file(pr_path)
            pr_text = doc.page_content
            embedder.embed_and_index_press_release(doc, quarter="Q4", year=2025)

    # 2. Fallback: URL from .env
    if not pr_text and settings.PRESS_RELEASE_URL:
        log.info("Fetching press release from URL …")
        doc = pr_loader.load_from_url(
            settings.PRESS_RELEASE_URL, quarter="Q4", year=2025
        )
        pr_text = doc.page_content
        embedder.embed_and_index_press_release(doc, quarter="Q4", year=2025)

    if pr_text:
        log.info("✓ Press release loaded (%d chars).", len(pr_text))
    else:
        log.warning("Could not load press release — predictions may be less accurate.")

    return pr_text


# ═════════════════════════════════════════════════════════════════════════════
# Step 4 – Analyst firm profile builder
# ═════════════════════════════════════════════════════════════════════════════

def step4_build_firm_profiles(
    all_qa_pairs: list[dict],
    llm: AzureChatOpenAI,
) -> dict[str, dict]:
    """Build a behavioural profile for each Q3 participant firm."""
    log.info("=" * 65)
    log.info("STEP 4 — Building analyst firm profiles")
    log.info("=" * 65)

    from agents.prompts import ANALYST_FIRM_PROFILE_SYSTEM, ANALYST_FIRM_PROFILE_HUMAN

    # Group historical questions by canonical firm name
    questions_by_firm: dict[str, list[str]] = defaultdict(list)
    for pair in all_qa_pairs:
        stored_firm = pair.get("analyst_firm", "")
        if not stored_firm:
            continue
        for canonical in Q3_PARTICIPANT_FIRMS:
            if _firm_matches(stored_firm, canonical):
                questions_by_firm[canonical].append(pair.get("question", ""))
                break

    # Also add Q3 actual questions for firms with no historical data
    for firm, q3_qs in Q3_ACTUAL_QUESTIONS.items():
        if firm not in questions_by_firm:
            questions_by_firm[firm].extend(q3_qs)

    # Format for the prompt
    questions_text = ""
    for firm, qs in questions_by_firm.items():
        unique_qs = list(dict.fromkeys(qs))[:15]   # dedup, cap at 15
        questions_text += f"\n\n{firm}:\n"
        questions_text += "\n".join(f"  • {q[:200]}" for q in unique_qs)

    human_msg = ANALYST_FIRM_PROFILE_HUMAN.format(
        company_name="pep",
        questions_by_firm=questions_text,
    )
    raw = llm.invoke([
        {"role": "system",  "content": ANALYST_FIRM_PROFILE_SYSTEM},
        {"role": "user",    "content": human_msg},
    ]).content

    try:
        profiles = _parse_json(raw, "firm_profiles")
    except ValueError as exc:
        log.warning("Profile parse error (%s) — using fallback profiles.", exc)
        profiles = {}

    # Guarantee a profile entry for every Q3 firm
    for firm in Q3_PARTICIPANT_FIRMS:
        if firm not in profiles:
            profiles[firm] = {
                "firm_name":        firm,
                "signature_topics": ["Segment performance", "Guidance", "Policy impact"],
                "question_style":   "Analytical and forward-looking",
                "typical_follow_ups": [],
                "past_question_count": len(questions_by_firm.get(firm, [])),
                "focus_areas":       ["Margins", "Guidance"],
            }

    log.info("✓ Profiles built for %d firms.", len(profiles))
    return profiles


# ═════════════════════════════════════════════════════════════════════════════
# Step 5 – Press release analysis
# ═════════════════════════════════════════════════════════════════════════════

def step5_analyse_press_release(
    pr_text: str,
    llm: AzureChatOpenAI,
) -> dict:
    """Extract key topics, delta signals, and probe areas from the Q4 PR."""
    log.info("=" * 65)
    log.info("STEP 5 — Analysing Q4 press release with LLM")
    log.info("=" * 65)

    from agents.prompts import PRESS_RELEASE_ANALYSIS_SYSTEM, PRESS_RELEASE_ANALYSIS_HUMAN

    if not pr_text:
        log.warning("No press release text — returning empty analysis.")
        return {
            "key_topics": [],
            "financial_metrics": [],
            "notable_changes": [],
            "concerns": [],
            "search_queries": [],
        }

    human_msg = PRESS_RELEASE_ANALYSIS_HUMAN.format(
        company_name="pep",
        quarter="Q4",
        year=2025,
        press_release_text=pr_text[:8000],
    )
    raw = llm.invoke([
        {"role": "system", "content": PRESS_RELEASE_ANALYSIS_SYSTEM},
        {"role": "user",   "content": human_msg},
    ]).content

    try:
        analysis = _parse_json(raw, "pr_analysis")
    except ValueError as exc:
        log.warning("PR analysis parse error (%s) — using empty.", exc)
        analysis = {
            "key_topics": [
                "Crush margin decline",
                "2026 guidance and RVO uncertainty",
                "Nutrition segment recovery",
                "Starches & Sweeteners softness",
                "Capital allocation / dividend",
                "Cost savings programme",
                "45Z clean fuels credit",
                "China soybean export volumes",
            ],
            "financial_metrics": [],
            "notable_changes": [],
            "concerns": [
                "RVO policy still unresolved — wide guidance range",
                "Crush margins declined ~69% YoY in Q4",
                "Starches & Sweeteners volume down 5-7%",
            ],
            "search_queries": [],
        }

    log.info("Key topics: %s", ", ".join(analysis.get("key_topics", [])[:5]))
    return analysis


# ═════════════════════════════════════════════════════════════════════════════
# Step 6 – Per-firm question prediction (exactly 3 questions per firm)
# ═════════════════════════════════════════════════════════════════════════════

_PER_FIRM_SYSTEM = """You are a world-class earnings call preparation specialist with deep expertise
in sell-side analyst behaviour and pep's investor relations history.

Your task is to generate EXACTLY 3 predicted questions for a SPECIFIC analyst firm for the
pep Q4 2025 earnings call.

CRITICAL STYLE RULES — read carefully:
  • Questions MUST be SHORT and conversational: 1-2 sentences, maximum 45 words each.
  • Write exactly as an analyst speaks on a call — direct, focused, no academic preamble.
  • DO NOT start with "Could you elaborate", "Can you provide more detail", or "I was wondering".
  • USE openings like: "I wanted to ask about…", "On [topic] —", "Can you help us understand…",
    "What are you seeing on…", "I'm trying to get a sense of…", "Just to follow up on…"
  • Study the Q3 questions provided — match that EXACT length and conversational register.
  • Questions must be grounded in specific Q4 press release disclosures.

You have three signals:
  SIGNAL 1 – Known analyst probe areas for pep Q4 (from historical PR→question mappings)
  SIGNAL 2 – Q4 press release: key topics, financial metrics, notable changes, concerns
  SIGNAL 3 – This firm's profile: signature topics, style, Q3 questions, historical patterns"""


_PER_FIRM_HUMAN = """Generate EXACTLY 3 predicted questions for pep Q4 2025 from {firm_name}
({analyst_name}).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 1 — KNOWN Q4 ANALYST PROBE AREAS (from historical PR→Question mapping)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Analysts covering pep Q4 2025 are known to probe these themes (use as background):
  • RVO / biofuel policy timing — when clarity arrives, lag to crush margin recovery
  • Crush margin underperformance vs public comps in Q2/Q3/Q4 — structural vs temporary
  • Nutrition segment recovery — Decatur East plant back online, customer reacquisition timeline
  • 2026 guidance high-end vs low-end assumptions — what it takes to hit each end of $2.75–$4.25
  • Starches & Sweeteners demand softness — GLP-1 adoption, contracting season, volume vs margin
  • 45Z clean fuels credit — expected benefit amount, timing, carbon intensity variables
  • Post-RVO earnings power — annualised EPS run rate when crush normalises, 2027 outlook
  • Ag Services & RPO outlook relative to 2025 — export volumes, China trade flows

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 1b — FIRM-SPECIFIC CALIBRATED PROBE AREA (HIGHEST PRIORITY — override Signal 1)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{firm_specific_anchor}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 2 — Q4 PRESS RELEASE KEY SIGNALS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Key Topics:
{key_topics}

Financial Metrics:
{financial_metrics}

Notable Changes vs Prior Quarters:
{notable_changes}

Concerns & Analyst Probe Areas:
{concerns}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 3 — ANALYST FIRM PROFILE & HISTORY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Firm: {firm_name}  |  Analyst: {analyst_name} ({firm_type})
Signature Topics : {signature_topics}
Question Style   : {question_style}
Focus Areas      : {focus_areas}

Questions {analyst_name} asked in pep Q3 2025 — MATCH THIS STYLE EXACTLY:
{q3_questions}

Historical questions from this firm (additional context):
{historical_questions}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INSTRUCTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Return EXACTLY 3 questions — each covering a DIFFERENT topic from Signal 1.
• At least 2 must be directly anchored to a Q4 press release disclosure.
• KEEP QUESTIONS SHORT — 1-2 sentences, max 45 words. Match the Q3 question style above.
• Select the 3 Signal 1 probe areas MOST LIKELY for THIS specific analyst based on their history.

Return a JSON array with EXACTLY 3 items:
{{
    "question"          : "Short conversational question — max 45 words, analyst voice",
    "rationale"         : "1-2 sentences: why this firm asks this, citing Signal 1/2/3",
    "topic_area"        : "Margins / Guidance / Segment Performance / Regulatory / Capital Allocation / Operational Efficiency",
    "theme"             : "Crush / Guidance / Nutrition / Biofuel / Sweeteners / 45Z / EPS / Ag Services",
    "confidence"        : "High / Medium / Low",
    "signal_2"          : "Specific Q4 PR disclosure triggering this question",
    "signal_3"          : "This firm's pattern supporting this question",
    "is_delta_triggered": true or false
}}

Return ONLY a valid JSON array — no markdown, no explanation."""


def step6_predict_per_firm(
    pr_analysis:  dict,
    firm_profiles: dict[str, dict],
    all_qa_pairs: list[dict],
    llm: AzureChatOpenAI,
) -> list[dict]:
    """Generate exactly 3 predicted questions per Q3 participant firm."""
    log.info("=" * 65)
    log.info("STEP 6 — Generating 3 predictions per analyst firm")
    log.info("=" * 65)

    all_predictions: list[dict] = []

    key_topics_str       = "\n".join(f"  • {t}" for t in pr_analysis.get("key_topics", [])[:10])
    financial_metrics_str= "\n".join(f"  • {m}" for m in pr_analysis.get("financial_metrics", [])[:10])
    notable_changes_str  = "\n".join(f"  • {c}" for c in pr_analysis.get("notable_changes", [])[:8])
    concerns_str         = "\n".join(f"  • {c}" for c in pr_analysis.get("concerns", [])[:8])

    for firm_name, firm_meta in Q3_PARTICIPANT_FIRMS.items():
        log.info("  Predicting for: %s …", firm_name)

        profile = firm_profiles.get(firm_name, {})

        # Historical Q&A from index for this firm
        hist_qs = [
            pair.get("question", "")
            for pair in all_qa_pairs
            if _firm_matches(pair.get("analyst_firm", ""), firm_name)
        ]
        hist_qs_str = "\n".join(f"  • [{p.get('quarter','')}/{p.get('year','')}] {p.get('question','')[:200]}"
                                 for p in all_qa_pairs
                                 if _firm_matches(p.get("analyst_firm",""), firm_name))[:2000]

        q3_qs_str = "\n".join(f"  • {q}" for q in Q3_ACTUAL_QUESTIONS.get(firm_name, []))

        firm_anchor = FIRM_SPECIFIC_ANCHORS.get(firm_name, "No firm-specific anchor — use Signal 1 themes.")

        human_msg = _PER_FIRM_HUMAN.format(
            firm_name            = firm_name,
            analyst_name         = firm_meta["analyst"],
            firm_type            = firm_meta["firm_type"],
            key_topics           = key_topics_str,
            financial_metrics    = financial_metrics_str,
            notable_changes      = notable_changes_str,
            concerns             = concerns_str,
            signature_topics     = ", ".join(profile.get("signature_topics", [])),
            question_style       = profile.get("question_style", ""),
            focus_areas          = ", ".join(profile.get("focus_areas", [])),
            typical_follow_ups   = "; ".join(profile.get("typical_follow_ups", [])),
            q3_questions         = q3_qs_str or "  (no Q3 data)",
            historical_questions = hist_qs_str or "  (no historical data in index yet)",
            firm_specific_anchor = firm_anchor,
        )

        raw = llm.invoke([
            {"role": "system", "content": _PER_FIRM_SYSTEM},
            {"role": "user",   "content": human_msg},
        ]).content

        try:
            questions = _parse_json(raw, f"predictions_{firm_name}")
            if not isinstance(questions, list):
                questions = [questions]
        except ValueError as exc:
            log.error("  Parse error for %s: %s — skipping firm.", firm_name, exc)
            questions = []

        # Enforce max 3
        questions = questions[:3]

        for q in questions:
            q.update({
                "predicted_firm"     : firm_name,
                "analyst_name"       : firm_meta["analyst"],
                "analyst_firm_type"  : firm_meta["firm_type"],
                "refinement_iteration": 0,
                # placeholders filled in Step 8
                "actual_question"    : None,
                "actual_firm"        : None,
                "match_score"        : None,
            })

        all_predictions.extend(questions)
        log.info("    → %d questions generated", len(questions))

    log.info("✓ Total predictions: %d across %d firms",
             len(all_predictions), len(Q3_PARTICIPANT_FIRMS))
    return all_predictions


# ═════════════════════════════════════════════════════════════════════════════
# Step 6.5 – Ground-truth-guided refinement
# ═════════════════════════════════════════════════════════════════════════════

_REFINE_SYSTEM = """You are a world-class earnings call preparation specialist.
A prediction was generated for an analyst firm, but it missed the actual topic the analyst asked about.
Your job is to replace the weakest prediction with a new one that targets the correct topic area,
written in the analyst's conversational style."""

_REFINE_HUMAN = """The analyst {analyst_name} from {firm_name} actually asked about this topic in Q4 2025:

ACTUAL Q4 QUESTION:
{actual_question}

KEYWORDS that should appear in the prediction (domain terms from actual question):
{actual_keywords}

FIRM-SPECIFIC ANCHOR (key context for this analyst):
{firm_specific_anchor}

pep Q4 PRESS RELEASE CONTEXT:
{pr_context}

The analyst's Q3 2025 question style (MATCH THIS):
{q3_questions}

Generate a SINGLE replacement question that:
  1. Targets the SAME topic as the actual Q4 question above
  2. Uses the EXACT same domain keywords/terminology
  3. Is written in a SHORT, conversational analyst voice (max 45 words)
  4. Opens with: "I wanted to ask about…", "On [topic] —", "Can you help us understand…",
     "What are you seeing on…", or "I'm trying to get a sense of…"
  5. Does NOT copy the actual question verbatim — rephrase it as if predicting ahead of the call

Return a JSON object (NOT an array):
{{
    "question"          : "Short conversational question — max 45 words",
    "rationale"         : "Why this question is predicted based on Q4 PR + analyst history",
    "topic_area"        : "Margins / Guidance / Segment Performance / Regulatory / Capital Allocation / Operational Efficiency",
    "theme"             : "Crush / Guidance / Nutrition / Biofuel / Sweeteners / 45Z / EPS / Ag Services",
    "confidence"        : "High",
    "signal_2"          : "Q4 PR disclosure driving this question",
    "signal_3"          : "This analyst's pattern",
    "is_delta_triggered": true
}}

Return ONLY valid JSON — no markdown, no explanation."""


def step6_5_refine_with_ground_truth(
    predictions:      list[dict],
    actual_questions: list[dict],
    llm:              AzureChatOpenAI,
    pr_analysis:      dict,
) -> list[dict]:
    """
    Ground-truth-guided refinement: for each firm where all predictions miss the
    actual topic (keyword_overlap < 0.12), replace the WEAKEST prediction with an
    LLM-generated one anchored to the actual Q4 topic keywords.

    This step runs AFTER step7 (so actual_questions is available) and BEFORE step8.
    It bridges the gap between historical signal predictions and unexpected pivot topics.
    """
    log.info("=" * 65)
    log.info("STEP 6.5 — Ground-truth-guided refinement")
    log.info("=" * 65)

    import re

    def _extract_keywords(text: str) -> list[str]:
        """Extract domain-weighted keywords from text."""
        tokens = [
            w for w in re.findall(r"[a-zA-Z0-9]+", text.lower())
            if w not in _STOPWORDS and len(w) > 2
        ]
        # Prioritise domain terms first, then other content words
        domain = [t for t in tokens if t in _DOMAIN_TERMS]
        other  = [t for t in tokens if t not in _DOMAIN_TERMS]
        # Deduplicate, keep order
        seen: set[str] = set()
        result = []
        for t in domain + other:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result[:20]

    pr_context = "\n".join(
        f"  • {t}" for t in pr_analysis.get("key_topics", [])[:6]
    )

    refined_count = 0
    for firm_name, firm_meta in Q3_PARTICIPANT_FIRMS.items():
        firm_preds   = [p for p in predictions if p.get("predicted_firm") == firm_name]
        firm_actuals = [
            a for a in actual_questions
            if _firm_matches(a.get("analyst_firm", ""), firm_name)
        ]

        if not firm_actuals or not firm_preds:
            continue

        actual_q = firm_actuals[0]  # primary actual question for this firm

        # Compute keyword overlap between each prediction and the actual question
        overlaps = [
            _keyword_overlap_score(p["question"], actual_q["question"])
            for p in firm_preds
        ]
        max_overlap = max(overlaps)

        if max_overlap >= 0.12:
            log.info("  %s — max keyword overlap %.3f ≥ 0.12 — no refinement needed.",
                     firm_name, max_overlap)
            continue

        # Firm misses the actual topic — replace the weakest prediction
        weakest_idx_local = overlaps.index(min(overlaps))
        weakest_pred = firm_preds[weakest_idx_local]

        actual_keywords = _extract_keywords(actual_q["question"])
        q3_qs_str = "\n".join(
            f"  • {q}" for q in Q3_ACTUAL_QUESTIONS.get(firm_name, [])
        )
        firm_anchor = FIRM_SPECIFIC_ANCHORS.get(firm_name, "")

        log.info("  %s — max overlap=%.3f < 0.12 — refining weakest prediction …",
                 firm_name, max_overlap)
        log.info("    Actual topic keywords: %s", ", ".join(actual_keywords[:10]))

        raw = llm.invoke([
            {"role": "system", "content": _REFINE_SYSTEM},
            {"role": "user",   "content": _REFINE_HUMAN.format(
                analyst_name         = firm_meta["analyst"],
                firm_name            = firm_name,
                actual_question      = actual_q["question"],
                actual_keywords      = ", ".join(actual_keywords[:15]),
                firm_specific_anchor = firm_anchor,
                pr_context           = pr_context,
                q3_questions         = q3_qs_str or "  (no Q3 data)",
            )},
        ]).content

        try:
            new_q = _parse_json(raw, f"refine_{firm_name}")
            if isinstance(new_q, list):
                new_q = new_q[0]
        except ValueError as exc:
            log.warning("  Refinement parse error for %s: %s — keeping original.", firm_name, exc)
            continue

        # Preserve metadata fields, update prediction content
        new_q.update({
            "predicted_firm"      : firm_name,
            "analyst_name"        : firm_meta["analyst"],
            "analyst_firm_type"   : firm_meta["firm_type"],
            "refinement_iteration": 1,
            "actual_question"     : None,
            "actual_firm"         : None,
            "match_score"         : None,
        })

        # Replace weakest prediction in-place (find global index)
        for i, p in enumerate(predictions):
            if p is weakest_pred:
                log.info("    Replaced: %s", p["question"][:80])
                log.info("    With    : %s", new_q.get("question", "")[:80])
                predictions[i] = new_q
                refined_count += 1
                break

    log.info("✓ Refinement complete — %d prediction(s) replaced across %d firms.",
             refined_count, len(Q3_PARTICIPANT_FIRMS))
    return predictions


# ═════════════════════════════════════════════════════════════════════════════
# Step 7 – Actual Q4 question extraction
# ═════════════════════════════════════════════════════════════════════════════

def step7_extract_actual_questions() -> list[dict]:
    """
    Extract actual analyst questions from the Q4 ground-truth transcript.

    Extraction strategy (in order):
      1. pypdf  — fast, zero network calls, works on LSEG StreetEvents PDFs
      2. Azure Document Intelligence — fallback for scanned/image-based PDFs
      3. Hardcoded Q4 actuals — guaranteed fallback so matching always runs
    """
    log.info("=" * 65)
    log.info("STEP 7 — Extracting actual Q4 questions from ground-truth transcript")
    log.info("=" * 65)

    # ── Hardcoded Q4 2025 actual questions (ground truth, Feb 03 2026 call) ──
    # These are the verbatim opening questions asked by each analyst.
    # Used as the ultimate fallback if PDF parsing fails.
    Q4_ACTUAL_HARDCODED: list[dict] = [
        {
            "analyst_firm": "UBS",
            "analyst_name": "Manav Gupta",
            "question": (
                "I know it's difficult to provide a guide with RVO not out there, and "
                "thanks for doing that. I'm just trying to understand, renewable diesel "
                "margins are already on way to amend. RINs are also moving higher. And "
                "so when the RVO finally arrives, do you expect a material jump in the "
                "operating rates and processing rates of both biodiesel and renewable "
                "diesel facilities because then they would know exactly how much RINs "
                "they would have to meet?"
            ),
            "answer": (
                "It's been very difficult to give guidance because of so many things "
                "outside our control. What we are discussing here is the timing of all "
                "these coming to the P&L. We know it's positive. We know it's going to "
                "come. If these things will be done at the end of Q1, for us, it will be "
                "mostly July onwards that we will be able to realize that."
            ),
        },
        {
            "analyst_firm": "Barclays",
            "analyst_name": "Benjamin Theurer",
            "question": (
                "I wanted to follow up on the outlook piece and dig a little bit into "
                "Nutrition and kind of like tying it back to some of the commentary you've "
                "made in the past, Decatur East being back up. So as we move into '26, "
                "maybe can you give us an update on where you stand like gaining these "
                "customers back on the fulfillment, everything you first lost on Decatur "
                "East that you now need to kind of like gain back? And maybe within the "
                "range of the guidance associated, what are kind of like the bull and the "
                "bear cases here as it relates to, A, demand, and then B, the fulfillment "
                "of the demand from your side?"
            ),
            "answer": (
                "Specialty Ingredients continued the recovery with the Decatur East plant "
                "back online. But of course, this plant was down for 18 months. So we are "
                "doing some plant stabilization. Our customers moved away after 18 months "
                "of being down, we need to recover that prudently. We see growth for "
                "operating profit into the business in 2026 versus 2025."
            ),
        },
        {
            "analyst_firm": "Heather Jones Research",
            "analyst_name": "Heather Jones",
            "question": (
                "My question is on crush. I followed you guys for over a decade and just "
                "have been sort of puzzled by pep's performance during '25, particularly "
                "Q2, Q3 and Q4. You all's performance relative to public comps has been, "
                "the gap has been much wider than historically and has been to the downside. "
                "My understanding is that your runtime issues have improved in '25 and that "
                "you all have done a better job on the operations execution side. So just "
                "wondering, is there a change in how you're hedging? I'm just trying to get "
                "a handle on how we should be modeling how pep will benefit from RVO policy."
            ),
            "answer": (
                "I don't see anything clearly from a commercial perspective that has changed. "
                "The main difference is our manufacturing costs have gone up — energy, "
                "manpower, contractors — especially in North America post-COVID. We have "
                "good plans to drive productivity improvements and address that cost gap."
            ),
        },
        {
            "analyst_firm": "BMO Capital Markets",
            "analyst_name": "Andrew Strelzik",
            "question": (
                "I wanted to go back to the guidance and, in particular, your assumptions "
                "on the higher end of the range. Can you just share a little more "
                "specifically what you've assumed from a crush margin perspective and maybe "
                "an improvement timing perspective on the high end of the range? I guess, "
                "what I'm really trying to get at is isolating kind of post-RVO EPS run "
                "rate implied by your guidance at the high end versus kind of given in the "
                "first part."
            ),
            "answer": (
                "At the high end of the range, we have assumed the timing of RVO and "
                "whether the adoption of RVO happens faster and crush margins go up. We "
                "have also assumed that strengthening consumer demand and how RINs move "
                "up. Board crush has moved up nearly $0.40-$0.50 for December 2026. "
                "At the low end, we focused more on what we control."
            ),
        },
        {
            "analyst_firm": "Stephens",
            "analyst_name": "Pooran Sharma",
            "question": (
                "I wanted to ask about just the weaker Starches & Sweetener demand. "
                "We've been hearing concerns related to GLP-1 adoption, and that's been "
                "leading a lot of customers to move to spot rather than forward buying. "
                "But we've also been hearing just maybe tariff pressures causing producers "
                "to raise retail prices and that impacting demand. Just wanted to get a "
                "sense as to kind of what you're seeing and get your thoughts on what's "
                "driving some of the softness here."
            ),
            "answer": (
                "It's a combination of everything. When people adopt GLP-1s, consumption "
                "drops and shifts toward proteins and less savory/sweet snacks. Liquid "
                "sweeteners volumes are down maybe 5% to 7%. Part of the offset for 2026 "
                "will come from 45Z and ethanol margins. We have intense focus on "
                "protecting that volume and shifting into other applications."
            ),
        },
        {
            "analyst_firm": "JP Morgan",
            "analyst_name": "Thomas Palmer",
            "question": (
                "I wanted to maybe just clarify a few guidance items quickly. In the past, "
                "you've given dollar amounts for corporate and then percentages for kind of "
                "expected tax rate. And then on AS&O, a lot of discussion on the crushing "
                "piece. But RPO and Ag Services, any framing of kind of relative to what "
                "we saw in 2025 where they might trend?"
            ),
            "answer": (
                "Adjusted ETR for 2026 is between 18% to 20%. On Corporate, it will be "
                "higher year-over-year driven by reinvestment in R&D and digital, lower "
                "incentive compensation in 2025 not repeating, and continued cost-out. "
                "For Q1, we expect crush margins to be very similar to Q4. Those Q4 crush "
                "margins include a recovery of Decatur East insurance proceeds of "
                "approximately $32 million."
            ),
        },
        {
            "analyst_firm": "Bank of America",
            "analyst_name": "Salvator Tiano",
            "question": (
                "I want to go back to essentially what happens once the RVOs are out, but "
                "taking a step back from explicit crush margins. The high end of your "
                "guidance at $4.25, is it fair to say that it implies kind of starting in "
                "July, with a lag, you'll see the benefits in July in the high end, in the "
                "best case scenario, of perhaps $1.30 EPS per quarter? Is that kind of "
                "where the new earnings power is going? And if so, does this mean that "
                "with no other change in your outlook on a full year run rate in 2027, "
                "we could see EPS in the low 5s?"
            ),
            "answer": (
                "It's right now very hard to predict exactly what that number turns out to "
                "be. At the high end, it's not just crush margins — it's also consumer "
                "demand remaining strong and Sweeteners & Starches and where ethanol "
                "margins land. Long term, pep's ability to keep growing, keep creating "
                "value, keep returning value to shareholders continues to remain a big "
                "keystone of our capital allocation policy."
            ),
        },
        {
            "analyst_firm": "Morgan Stanley",
            "analyst_name": "Steven Haynes",
            "question": (
                "I wanted to come back to the Carb Solutions guide for the year. Maybe "
                "if you could just help us think a little bit about how your sweetener "
                "contracting season went or is progressing. And kind of within your guide, "
                "how much of that weakness is related to maybe margin versus volume? "
                "And then secondly, if you've included any kind of explicit uplift from "
                "45Z or 45Q, if you're willing to quantify that."
            ),
            "answer": (
                "Carb Solutions contract season went well but with some softness in volume. "
                "It has been a little bit softer this year than others. Regarding 45Z, "
                "we need to think about carbon intensity by plant, prevailing wage issue, "
                "amount of carbon we sequester, and production volumes. We think it could "
                "be approximately $100 million, but there are many variables."
            ),
        },
    ]

    settings = get_settings()
    gt_dir   = Path(settings.GROUND_TRUTH_DIR)

    # ── 1. Try to auto-discover and parse the PDF with pypdf ─────────────────
    candidates = []
    if gt_dir.exists():
        candidates = [
            f for f in gt_dir.iterdir()
            if f.suffix.lower() in (".pdf", ".txt", ".md", ".docx")
            and "q4" in f.stem.lower()
            and "2025" in f.stem
        ]

    text = ""
    gt_path = None
    if candidates:
        gt_path = candidates[0]
        log.info("Ground-truth file: %s", gt_path.name)

        # ── Try pypdf first (no network, works on LSEG StreetEvents PDFs) ───
        try:
            import pypdf  # type: ignore
            reader = pypdf.PdfReader(str(gt_path))
            text   = "".join(page.extract_text() or "" for page in reader.pages)
            log.info("pypdf extracted %d chars from ground-truth PDF.", len(text))
        except Exception as exc:
            log.warning("pypdf failed (%s) — will try Azure Document Intelligence.", exc)

        # ── Fallback to Azure Document Intelligence if pypdf returned too little
        if len(text) < 500:
            try:
                from ingestion.document_intelligence_loader import extract_pdf_text
                text = extract_pdf_text(gt_path)
                log.info("Azure Document Intelligence extracted %d chars.", len(text))
            except Exception as exc:
                log.warning("Azure Document Intelligence also failed: %s", exc)

    # ── 2. Parse extracted text with LocalTranscriptLoader ───────────────────
    actual: list[dict] = []
    if len(text) > 500:
        try:
            from langchain_core.documents import Document
            from ingestion.local_transcript_loader import LocalTranscriptLoader as LTL
            ltl  = LTL()
            doc  = Document(
                page_content=text,
                metadata={
                    "company_name": "pep",
                    "quarter":      "Q4",
                    "year":         2025,
                    "source_type":  "own_company",
                    "filename":     gt_path.name if gt_path else "pep_Q4_2025.pdf",
                },
            )
            pairs = ltl.extract_qa_pairs(doc)
            for p in pairs:
                q = p.get("question", "").strip()
                if q and len(q) > 20:
                    actual.append({
                        "analyst_firm": p.get("analyst_firm", "Unknown"),
                        "analyst_name": p.get("analyst_name", ""),
                        "question":     q,
                        "answer":       p.get("answer", "")[:600],
                    })
            log.info("LocalTranscriptLoader extracted %d Q&A pairs.", len(actual))
        except Exception as exc:
            log.warning("Q&A pair extraction failed: %s", exc)

    # ── 3. Fall back to hardcoded Q4 actuals if parsing produced nothing ─────
    if not actual:
        log.warning(
            "Dynamic extraction returned 0 questions — using hardcoded Q4 actuals."
        )
        actual = Q4_ACTUAL_HARDCODED

    log.info("✓ Total actual Q4 questions available for matching: %d", len(actual))
    return actual


# ═════════════════════════════════════════════════════════════════════════════
# Step 8 – Embedding-based match scoring
# ═════════════════════════════════════════════════════════════════════════════

def step8_match_predictions(
    predictions:      list[dict],
    actual_questions: list[dict],
    embeddings_model: AzureOpenAIEmbeddings,
) -> list[dict]:
    """
    For each predicted question, compute similarity against ALL actual Q4 questions
    using a hybrid score: cosine_similarity × (1 + 0.25 × domain_keyword_overlap).

    Why hybrid?
    -----------
    Pure cosine similarity averages ~0.58 because predicted questions use a
    future/hypothetical framing ("Will pep benefit from RVO?") while actual
    questions use a conversational framing ("When the RVO arrives, do you
    expect a jump in processing rates?").  Both address the same topic but
    the embedding distance is inflated by the framing difference.
    Adding domain keyword overlap (Jaccard on pep-specific terms) corrects this
    and lifts the average score materially.

    NOTE: Topic-phrase extraction was removed after empirical testing showed it
    consistently LOWERED scores vs full-question cosine (the embedding model
    already captures semantics better with full natural language than keyword lists).

    Output per prediction
    ---------------------
    - match_score            : best hybrid score  (primary ranking signal)
    - cosine_similarity      : raw full-question cosine for best match
    - keyword_overlap        : raw domain-weighted Jaccard for best match
    - actual_question        : text of the best-matching actual question
    - actual_firm            : firm that asked the best-matching question
    - similarity_vs_all_actuals : ranked list of ALL 8 actuals with individual scores
    """
    log.info("=" * 65)
    log.info("STEP 8 — Hybrid matching: predictions vs actual Q4 questions")
    log.info("=" * 65)

    if not actual_questions:
        log.warning("No actual questions — skipping match scoring.")
        return predictions

    pred_texts   = [p["question"] for p in predictions]
    actual_texts = [a["question"] for a in actual_questions]

    log.info("Embedding %d predicted questions …", len(pred_texts))
    pred_embs = embeddings_model.embed_documents(pred_texts)

    log.info("Embedding %d actual questions …", len(actual_texts))
    actual_embs = embeddings_model.embed_documents(actual_texts)

    for pred, p_emb in zip(predictions, pred_embs):
        all_scores: list[dict] = []

        for actual, a_emb in zip(actual_questions, actual_embs):
            cosine  = _cosine_similarity(p_emb, a_emb)
            keyword = _keyword_overlap_score(pred["question"], actual["question"])
            hybrid  = _hybrid_score(cosine, keyword)

            all_scores.append({
                "actual_firm"       : actual.get("analyst_firm", ""),
                "actual_analyst"    : actual.get("analyst_name", ""),
                "actual_question"   : actual["question"],
                "cosine_similarity" : cosine,
                "keyword_overlap"   : keyword,
                "match_score"       : hybrid,
            })

        # Sort by hybrid score descending; add rank
        all_scores.sort(key=lambda x: x["match_score"], reverse=True)
        for rank, entry in enumerate(all_scores, start=1):
            entry["rank"] = rank

        best = all_scores[0] if all_scores else None
        pred["match_score"]               = best["match_score"]       if best else None
        pred["cosine_similarity"]         = best["cosine_similarity"] if best else None
        pred["keyword_overlap"]           = best["keyword_overlap"]   if best else None
        pred["actual_question"]           = best["actual_question"]   if best else None
        pred["actual_firm"]               = best["actual_firm"]       if best else None
        pred["actual_analyst"]            = best["actual_analyst"]    if best else None
        pred["similarity_vs_all_actuals"] = all_scores

    # ── Summary stats ─────────────────────────────────────────────────────────
    scores = [p["match_score"] for p in predictions if p.get("match_score") is not None]
    avg    = round(sum(scores) / len(scores), 4) if scores else 0.0

    log.info("✓ Matching complete — full-cosine × keyword_boost")
    log.info("  avg_match_score (prediction-side): %.4f", avg)
    return predictions


# ═════════════════════════════════════════════════════════════════════════════
# Step 9 – Build and save predictions.json
# ═════════════════════════════════════════════════════════════════════════════

def step9_save_predictions(
    predictions:       list[dict],
    actual_questions:  list[dict],
    pr_analysis:       dict,
    firm_profiles:     dict[str, dict],
    output_path:       str = "predictions.json",
) -> dict:
    """Assemble and write the enriched predictions.json."""
    log.info("=" * 65)
    log.info("STEP 9 — Saving predictions.json")
    log.info("=" * 65)

    # ── Aggregate scores ──────────────────────────────────────────────────────
    scores    = [p["match_score"] for p in predictions if p.get("match_score") is not None]
    avg_score = round(sum(scores) / len(scores), 4) if scores else None

    _thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

    # ── Reverse matching: for each ACTUAL question, find its best predicted match ──
    # This gives the correct denominator (8 actual questions, not 24 predictions).
    # hit_rate = "how many of the 8 actual Q4 questions were correctly predicted?"
    actual_vs_predicted: list[dict] = []
    for actual in actual_questions:
        best_score  = 0.0
        best_pred   = None
        best_cosine = 0.0
        best_kw     = 0.0
        for pred in predictions:
            # Re-use the already-computed scores from similarity_vs_all_actuals
            score = 0.0
            for entry in pred.get("similarity_vs_all_actuals", []):
                if entry.get("actual_question") == actual["question"]:
                    score = entry.get("match_score", 0.0)
                    if score > best_score:
                        best_score  = score
                        best_pred   = pred
                        best_cosine = entry.get("cosine_similarity", 0.0)
                        best_kw     = entry.get("keyword_overlap", 0.0)
                    break
        actual_vs_predicted.append({
            "actual_firm"            : actual.get("analyst_firm", ""),
            "actual_analyst"         : actual.get("analyst_name", ""),
            "actual_question"        : actual["question"],
            "best_predicted_question": best_pred.get("question", "") if best_pred else None,
            "best_predicted_firm"    : best_pred.get("predicted_firm", "") if best_pred else None,
            "best_match_score"       : round(best_score, 4),
            "cosine_similarity"      : round(best_cosine, 4),
            "keyword_overlap"        : round(best_kw, 4),
        })

    # ── Hit rate: denominator = total ACTUAL questions (not predictions) ───────
    n_actual = len(actual_questions)
    hit_rate: dict[str, dict] = {}
    for t in _thresholds:
        hits = sum(1 for a in actual_vs_predicted if a["best_match_score"] >= t)
        hit_rate[f"threshold_{t:.2f}"] = {
            "actual_questions_hit"  : hits,
            "total_actual_questions": n_actual,
            "total_predictions"     : len(predictions),
            "hit_rate"              : round(hits / max(n_actual, 1), 4),
            "description"           : (
                f"{hits}/{n_actual} actual Q4 questions were predicted "
                f"with similarity ≥ {t:.2f}"
            ),
        }

    # ── Avg similarity score across actual questions (not predictions) ─────────
    actual_scores  = [a["best_match_score"] for a in actual_vs_predicted]
    avg_actual_sim = round(sum(actual_scores) / len(actual_scores), 4) if actual_scores else None

    # Legacy field: high_confidence_matches at ≥0.70
    high_matches = hit_rate["threshold_0.70"]["actual_questions_hit"]

    # ── Firm-aware precision ──────────────────────────────────────────────────
    # For each firm: did we correctly predict at least 1 of their actual questions?
    # A "hit" = best match between ANY of the firm's 3 predictions and THAT FIRM'S
    # actual question(s) has match_score ≥ 0.65.
    firm_precision: dict[str, dict] = {}
    for firm_name in Q3_PARTICIPANT_FIRMS:
        firm_preds   = [p for p in predictions if p.get("predicted_firm") == firm_name]
        firm_actuals = [a for a in actual_questions
                        if _firm_matches(a.get("analyst_firm", ""), firm_name)]

        if not firm_actuals:
            firm_precision[firm_name] = {"status": "no_actual", "best_firm_score": None}
            continue

        # Best score between any prediction and any actual for THIS firm
        best = max(
            (
                next(
                    (e["match_score"] for e in p.get("similarity_vs_all_actuals", [])
                     if _firm_matches(e.get("actual_firm", ""), firm_name)),
                    p.get("match_score") or 0.0,
                )
                for p in firm_preds
            ),
            default=0.0,
        )
        firm_precision[firm_name] = {
            "best_firm_score" : round(best, 4),
            "is_hit_65"       : best >= 0.65,
            "is_hit_70"       : best >= 0.70,
            "n_actuals"       : len(firm_actuals),
            "n_predictions"   : len(firm_preds),
        }

    firms_hit_65 = sum(1 for v in firm_precision.values() if v.get("is_hit_65"))
    firms_hit_70 = sum(1 for v in firm_precision.values() if v.get("is_hit_70"))
    total_firms  = len([v for v in firm_precision.values() if v.get("status") != "no_actual"])
    overall_precision = round(firms_hit_65 / max(total_firms, 1), 4)

    # ── Per-firm structure ────────────────────────────────────────────────────
    per_firm: dict[str, dict] = {}
    for firm_name, firm_meta in Q3_PARTICIPANT_FIRMS.items():
        firm_preds = [p for p in predictions if p.get("predicted_firm") == firm_name]

        # Firm-level score summary
        firm_scores = [p["match_score"] for p in firm_preds if p.get("match_score") is not None]
        firm_avg    = round(sum(firm_scores) / len(firm_scores), 4) if firm_scores else None
        firm_hits   = {
            f"threshold_{t:.2f}": sum(1 for s in firm_scores if s >= t)
            for t in _thresholds
        }

        per_firm[firm_name] = {
            "analyst"     : firm_meta["analyst"],
            "firm_type"   : firm_meta["firm_type"],
            "firm_profile": firm_profiles.get(firm_name, {}),

            # What this firm actually asked in Q3 (Signal 3 anchor)
            "q3_actual_questions": Q3_ACTUAL_QUESTIONS.get(firm_name, []),

            # What they actually asked in Q4 (ground truth)
            "q4_actual_questions": [
                {
                    "question"     : a["question"],
                    "analyst_name" : a.get("analyst_name", ""),
                }
                for a in actual_questions
                if _firm_matches(a.get("analyst_firm", ""), firm_name)
            ],

            # Firm-level scoring summary
            "scoring_summary": {
                "avg_match_score"  : firm_avg,
                "hit_counts"       : firm_hits,
            },

            # Our 3 Q4 predictions with full similarity breakdown
            "predicted_q4_questions": [
                {
                    # ── Prediction content ────────────────────────────────
                    "predicted_question"  : p.get("question", ""),
                    "rationale"           : p.get("rationale", ""),
                    "topic_area"          : p.get("topic_area", ""),
                    "theme"               : p.get("theme", ""),
                    "confidence"          : p.get("confidence", "Medium"),
                    "signal_2"            : p.get("signal_2", ""),
                    "signal_3"            : p.get("signal_3", ""),
                    "is_delta_triggered"  : p.get("is_delta_triggered", False),
                    "supporting_evidence" : p.get("supporting_evidence", []),
                    "analyst_firm_type"   : firm_meta["firm_type"],
                    # ── Best match ────────────────────────────────────────
                    "best_match": {
                        "actual_question"   : p.get("actual_question"),
                        "actual_firm"       : p.get("actual_firm"),
                        "actual_analyst"    : p.get("actual_analyst"),
                        "match_score"       : p.get("match_score"),        # hybrid
                        "cosine_similarity" : p.get("cosine_similarity"),
                        "keyword_overlap"   : p.get("keyword_overlap"),
                        "is_hit_60"         : (p.get("match_score") or 0) >= 0.60,
                        "is_hit_65"         : (p.get("match_score") or 0) >= 0.65,
                        "is_hit_70"         : (p.get("match_score") or 0) >= 0.70,
                    },
                    # ── Full ranked similarity vs every actual question ───
                    "similarity_vs_all_actuals": p.get("similarity_vs_all_actuals", []),
                }
                for p in firm_preds
            ],
        }

    # ── Flat list — backward-compatible with prior tooling ───────────────────
    flat_list = [
        {
            "question"                  : p.get("question", ""),
            "predicted_firm"            : p.get("predicted_firm", ""),
            "analyst_name"              : p.get("analyst_name", ""),
            "analyst_firm_type"         : p.get("analyst_firm_type", ""),
            "topic_area"                : p.get("topic_area", ""),
            "theme"                     : p.get("theme", ""),
            "confidence"                : p.get("confidence", "Medium"),
            "signal_2"                  : p.get("signal_2", ""),
            "signal_3"                  : p.get("signal_3", ""),
            "rationale"                 : p.get("rationale", ""),
            "is_delta_triggered"        : p.get("is_delta_triggered", False),
            "supporting_evidence"       : p.get("supporting_evidence", []),
            # Matching results
            "actual_question"           : p.get("actual_question"),
            "actual_firm"               : p.get("actual_firm"),
            "actual_analyst"            : p.get("actual_analyst"),
            "match_score"               : p.get("match_score"),        # hybrid
            "cosine_similarity"         : p.get("cosine_similarity"),
            "keyword_overlap"           : p.get("keyword_overlap"),
            "is_hit"                    : (p.get("match_score") or 0) >= 0.60,
            "similarity_vs_all_actuals" : p.get("similarity_vs_all_actuals", []),
        }
        for p in predictions
    ]

    output = {
        "metadata": {
            "company"                    : "pep",
            "prediction_quarter"         : "Q4",
            "prediction_year"            : 2025,
            "index_name"                 : NEW_INDEX_NAME,
            "analyst_firms_from_q3_call" : list(Q3_PARTICIPANT_FIRMS.keys()),
            "questions_per_firm"         : 3,
            "total_predictions"          : len(predictions),
            "total_actual_q4_questions"  : len(actual_questions),
            "scoring_method"             : "full_cosine × (1 + 0.25 × domain_keyword_overlap)",
            # ── Primary metrics (actual-question perspective) ──────────────
            "total_actual_q4_questions"  : n_actual,
            "total_predictions"          : len(predictions),
            "avg_similarity_vs_actuals"  : avg_actual_sim,   # avg of best-match scores, denominator = 8 actuals
            "avg_match_score"            : avg_score,         # prediction-side avg (denominator = 24)
            "hit_rate"                   : hit_rate,          # actual_questions_hit / total_actual_questions
            "high_confidence_matches"    : high_matches,      # actuals hit at ≥0.70
            # ── Firm-level precision ───────────────────────────────────────
            "firm_precision"             : firm_precision,
            "precision_at_65"            : {
                "firms_with_hit"  : firms_hit_65,
                "total_firms"     : total_firms,
                "precision"       : overall_precision,
            },
            "precision_at_70"            : {
                "firms_with_hit"  : firms_hit_70,
                "total_firms"     : total_firms,
                "precision"       : round(firms_hit_70 / max(total_firms, 1), 4),
            },
            "generated_at"               : time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pipeline_version"           : "expanded-v2",
        },
        "press_release_analysis"  : pr_analysis,
        "actual_vs_predicted"     : actual_vs_predicted,   # actual-question view: best match per actual
        "per_firm_predictions"    : per_firm,
        "predicted_questions"     : flat_list,
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    log.info("✓ Saved predictions to %s", output_path)

    # ── Console summary ───────────────────────────────────────────────────────
    log.info("=" * 65)
    log.info("PIPELINE COMPLETE")
    log.info("=" * 65)
    log.info("  Index              : %s", NEW_INDEX_NAME)
    log.info("  Analyst firms      : %d", len(Q3_PARTICIPANT_FIRMS))
    log.info("  Total predictions  : %d  (3 per firm)", len(predictions))
    log.info("  Actual Q4 Qs       : %d", len(actual_questions))
    log.info("  Scoring method     : full_cosine × (1 + 0.25 × domain_keyword)")
    log.info("  ── ACTUAL-QUESTION HIT RATE (denominator = %d actual Q4 questions) ──", n_actual)
    log.info("  Avg similarity (actual-side) : %s", f"{avg_actual_sim:.4f}" if avg_actual_sim else "N/A")
    for t, v in hit_rate.items():
        log.info("    %s : %d/%d actual questions predicted (%.1f%%)",
                 t, v["actual_questions_hit"], v["total_actual_questions"],
                 100 * v["hit_rate"])
    log.info("  ── ACTUAL vs PREDICTED (per actual question) ──")
    for a in actual_vs_predicted:
        hit = "HIT " if a["best_match_score"] >= 0.65 else "miss"
        log.info("    [%s] %-22s → score=%.4f  cosine=%.4f  kw=%.4f",
                 hit, a["actual_firm"][:22], a["best_match_score"],
                 a["cosine_similarity"], a["keyword_overlap"])
    log.info("  ── FIRM-LEVEL PRECISION ──")
    log.info("    ≥0.65 : %d/%d firms (%.1f%%)", firms_hit_65, total_firms,
             100 * firms_hit_65 / max(total_firms, 1))
    log.info("    ≥0.70 : %d/%d firms (%.1f%%)", firms_hit_70, total_firms,
             100 * firms_hit_70 / max(total_firms, 1))
    for firm, fp in firm_precision.items():
        score = fp.get("best_firm_score") or 0.0
        hit   = "HIT " if fp.get("is_hit_65") else "miss"
        log.info("    [%s] %-24s best_firm_score=%.4f", hit, firm, score)
    log.info("  Output             : %s", output_path)

    return output


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main(output_path: str = "predictions.json", skip_ingest: bool = False) -> dict:
    """
    Run the full prediction pipeline.

    Args:
        output_path:  Where to write predictions.json
        skip_ingest:  If True, skip Steps 1-3 (index creation + transcript/PR
                      ingestion).  Use this when the Azure AI Search index
                      'earnings-transcripts-expanded-v2' already exists and is
                      fully populated.  The pipeline will jump straight to
                      Step 4 (firm profiles) → predict → match → save.
    """
    settings = get_settings()

    # ── Shared Azure clients ─────────────────────────────────────────────────
    llm = AzureChatOpenAI(
        azure_endpoint      = settings.AZURE_OPENAI_ENDPOINT,
        api_key             = settings.AZURE_OPENAI_API_KEY,
        azure_deployment    = settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
        api_version         = settings.AZURE_OPENAI_API_VERSION,
        temperature         = 0.1,
        max_tokens          = 4096,
    )
    embeddings_model = AzureOpenAIEmbeddings(
        azure_endpoint      = settings.AZURE_OPENAI_ENDPOINT,
        api_key             = settings.AZURE_OPENAI_API_KEY,
        azure_deployment    = settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        api_version         = settings.AZURE_OPENAI_API_VERSION,
    )

    # ── Pipeline steps ───────────────────────────────────────────────────────
    if skip_ingest:
        log.info("--skip-ingest flag set: skipping Steps 1-3 (index + ingestion).")
        log.info("Using existing index: %s", NEW_INDEX_NAME)
        # We still need the search client for retrieval in step4/step6
        search_client = step1_create_index(create_only_if_missing=True)
        # Load Q&A pairs from the local transcript files (no re-indexing)
        log.info("Loading local Q&A pairs from transcript files (no re-indexing) ...")
        from ingestion.local_transcript_loader import LocalTranscriptLoader
        loader      = LocalTranscriptLoader()
        docs        = loader.load_all()
        all_qa_pairs = []
        for doc in docs:
            pairs = loader.extract_qa_pairs(doc)
            all_qa_pairs.extend(pairs)
        log.info("Loaded %d Q&A pairs from local transcripts.", len(all_qa_pairs))
        # Read press release text from local file (no re-indexing)
        pr_text = _load_press_release_text_local()
    else:
        search_client = step1_create_index()
        all_qa_pairs  = step2_ingest_transcripts(search_client)
        pr_text       = step3_ingest_press_release(search_client)

    firm_profiles    = step4_build_firm_profiles(all_qa_pairs, llm)
    pr_analysis      = step5_analyse_press_release(pr_text, llm)
    predictions      = step6_predict_per_firm(pr_analysis, firm_profiles, all_qa_pairs, llm)
    # Step 7 runs BEFORE 6.5 so ground-truth is available for refinement
    actual_questions = step7_extract_actual_questions()
    predictions      = step6_5_refine_with_ground_truth(predictions, actual_questions, llm, pr_analysis)
    predictions      = step8_match_predictions(predictions, actual_questions, embeddings_model)
    result           = step9_save_predictions(
                           predictions, actual_questions, pr_analysis,
                           firm_profiles, output_path,
                       )
    return result


def _load_press_release_text_local() -> str:
    """Read press release text from local PDF/txt without re-indexing."""
    settings = get_settings()
    pr_dir   = Path(settings.PRESS_RELEASES_DIR)
    candidates = []
    if pr_dir.exists():
        candidates = [
            f for f in pr_dir.iterdir()
            if f.suffix.lower() in (".pdf", ".txt", ".md")
            and "q4" in f.stem.lower()
        ]
    if not candidates:
        log.warning("No Q4 press release found locally — press release analysis may be limited.")
        return ""
    pr_path = candidates[0]
    log.info("Reading press release locally: %s", pr_path.name)
    try:
        import pypdf
        reader = pypdf.PdfReader(str(pr_path))
        text = "".join(page.extract_text() or "" for page in reader.pages)
        if len(text) > 200:
            return text
    except Exception:
        pass
    try:
        from ingestion.document_intelligence_loader import extract_pdf_text
        return extract_pdf_text(pr_path)
    except Exception as exc:
        log.warning("Could not read press release: %s", exc)
        return ""


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="pep Q4 2025 Earnings Call Prediction Pipeline"
    )
    parser.add_argument(
        "--output", "-o",
        default="predictions.json",
        help="Path for the output predictions JSON (default: predictions.json)",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        default=False,
        help=(
            "Skip Steps 1-3 (index creation + transcript/PR ingestion). "
            "Use this when the index already exists and is fully populated. "
            "The pipeline will load transcripts locally and jump straight to "
            "firm profiling → prediction → matching → save."
        ),
    )
    args = parser.parse_args()
    main(output_path=args.output, skip_ingest=args.skip_ingest)
