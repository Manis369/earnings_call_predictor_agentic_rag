"""
LangGraph state definition for the Earnings Call Question Prediction pipeline (v4).

New in v4:
  - press_release_history        – Q1-Q3 press release texts for delta comparison
  - press_release_delta          – What changed between Q4 and prior quarters (analyst probe areas)
  - pr_to_question_patterns      – Learned PR→Analyst Question mappings from Q1-Q3 (v4 core)
  - analyst_firm_profiles        – Per-firm question patterns derived from historical data
  - ground_truth_qa_pairs        – Full Q&A with analyst firm info (for per-firm evaluation)
  - PredictedQuestion.predicted_firm       – Which analyst firm is likely to ask this
  - PredictedQuestion.is_delta_triggered   – Whether this Q was triggered by a PR delta
  - EvaluationResults.per_firm_stats       – Per-analyst-firm hit rates (v4 key addition)

State flows through these nodes (v4 parallel graph):
  [parallel] analyze_press_release  +  compare_press_releases
  → [parallel] retrieve_historical_questions  +  retrieve_competitor_questions
            +  analyze_pr_transcript_pairs  (KEY NEW NODE: learns PR→Q mappings from Q1-Q3)
  → build_analyst_firm_profiles
  → analyze_patterns
  → synthesize_predicted_questions  (now uses PR→Q patterns as primary signal)
  → deduplicate_and_rank
  → [optional] evaluate_predictions → [loop] refine_predictions → evaluate_predictions
"""
import operator
from typing import Any, Optional, Annotated
from typing_extensions import TypedDict


class PressReleaseAnalysis(TypedDict):
    """Structured output from the press release analysis node."""
    key_topics: list[str]           # e.g. ["revenue growth", "margin compression"]
    financial_metrics: list[str]    # e.g. ["EPS $1.23", "Revenue $5.4B", "EBITDA margin 24%"]
    notable_changes: list[str]      # e.g. ["Guidance raised", "New acquisition announced"]
    concerns: list[str]             # e.g. ["Supply chain headwinds", "FX impact"]
    search_queries: list[str]       # Derived queries for vector search


class PressReleaseDelta(TypedDict):
    """
    Output from compare_press_releases node (v4 NEW).
    Captures what changed between Q4 and Q1-Q3 press releases —
    these are precisely the signals analysts will probe.
    """
    new_metrics: list[str]              # Metrics/disclosures appearing for first time in Q4
    significantly_changed: list[str]    # Metrics that shifted materially vs prior quarters
    omitted_topics: list[str]           # Topics in Q1-Q3 PRs but absent from Q4 (gaps analysts probe)
    language_shifts: list[str]          # Notable changes in tone/framing vs prior quarter PRs
    analyst_probe_areas: list[str]      # High-priority areas most likely to draw analyst questions
    delta_summary: str                  # 2-3 sentence human-readable summary of key changes


class AnalystFirmProfile(TypedDict):
    """Profile for a single analyst firm, derived from historical questions (v4 NEW)."""
    firm_name: str
    signature_topics: list[str]         # Topics this firm consistently focuses on
    question_style: str                 # e.g. "detailed quantitative", "big-picture strategic"
    typical_follow_ups: list[str]       # Types of follow-up questions this firm tends to ask
    past_question_count: int            # Number of historical questions from this firm
    focus_areas: list[str]              # e.g. ["margins", "capital allocation", "guidance"]


class PredictedQuestion(TypedDict):
    """A single predicted analyst question (v4 updated)."""
    question: str
    rationale: str                      # Why this question is likely to be asked
    topic_area: str                     # e.g. "Revenue Growth", "Margins", "Guidance"
    predicted_firm: str                 # v4 NEW: "Goldman Sachs", "BMO Capital", "Multiple Firms"
    analyst_firm_type: str              # "Buy-side" | "Sell-side" | "Both"
    confidence: str                     # "High" | "Medium" | "Low"
    supporting_evidence: list[str]      # Historical questions / delta signals that inspired this
    is_delta_triggered: bool            # v4 NEW: True if caused by a Q4 vs prior-quarter delta
    refinement_iteration: int           # 0 = initial synthesis; >0 = added during refinement


class PerFirmStats(TypedDict):
    """Evaluation stats for a single analyst firm (v4 NEW)."""
    firm_name: str
    n_actual: int               # total questions asked by this firm in Q4
    n_covered: int              # how many were matched by our predictions
    n_missed: int
    hit_rate: float             # n_covered / n_actual
    avg_max_similarity: float
    missed_questions: list[str]
    # Was this firm's attribution correct? (of predicted questions tagged to this firm)
    n_predicted_for_firm: int   # questions we predicted FOR this firm
    n_firm_predictions_correct: int  # of those, how many were actually asked by this firm
    firm_attribution_precision: float  # n_firm_predictions_correct / n_predicted_for_firm


class EvaluationResults(TypedDict):
    """Metrics from comparing predictions against the ground-truth Q4 transcript."""
    n_actual: int
    n_predicted: int
    hit_rate: float             # % of actual Qs matched by a prediction (recall proxy)
    precision: float            # % of predictions matched by an actual Q
    avg_max_similarity: float   # average best-match cosine sim per actual question
    mrr: float                  # mean reciprocal rank
    similarity_threshold: float
    missed_questions: list[dict[str, Any]]  # actual Qs not covered by predictions
    best_matches: list[dict[str, Any]]      # per-actual best predicted match + score
    n_missed: int
    n_covered: int
    per_firm_stats: dict[str, Any]          # v4 NEW: per-analyst-firm metrics


class AgentState(TypedDict):
    """Full pipeline state passed between LangGraph nodes (v4)."""

    # ── Inputs ─────────────────────────────────────────────────────────────────
    press_release_text: str         # Q4 press release text (current quarter)
    company_name: str
    quarter: str
    year: int

    # v4 NEW: Q1-Q3 historical press releases for delta comparison.
    # Each entry: {"quarter": "Q1", "year": 2025, "text": "full PR text..."}
    press_release_history: list[dict[str, Any]]

    # ── Node 1a output: Q4 press release analysis ──────────────────────────────
    press_release_analysis: Optional[PressReleaseAnalysis]

    # ── Node 1b output: Delta vs prior quarters (v4 NEW) ──────────────────────
    press_release_delta: Optional[PressReleaseDelta]

    # ── Node 2 output: Historical Q&A from own company transcripts ─────────────
    historical_questions: list[dict[str, Any]]

    # ── Node 3 output: Q&A from competitor transcripts ─────────────────────────
    competitor_questions: list[dict[str, Any]]

    # ── Node 3b output: PR→Q learned mappings from Q1-Q3 (v4 CORE NEW NODE) ───
    # For each historical quarter, maps PR content → actual analyst questions asked.
    # Provides the "transformation function" the synthesis node uses to predict Q4.
    # Each entry: {
    #   "quarter": "Q1", "year": 2025,
    #   "pr_to_question_mappings": [{pr_signal, question, analyst_firm, topic_area, pattern}],
    #   "firm_patterns": {firm_name: "what this firm focused on given the PR"},
    #   "key_pr_triggers": ["list of PR signals that reliably generated analyst questions"]
    # }
    pr_to_question_patterns: list[dict[str, Any]]

    # ── Node 4 output: Analyst firm profiles (v4 NEW) ─────────────────────────
    # Maps firm_name → AnalystFirmProfile dict
    analyst_firm_profiles: dict[str, Any]

    # ── Node 5 output: Pattern analysis ────────────────────────────────────────
    patterns: list[str]
    hot_topics: list[str]

    # ── Node 6 output: Per-firm predicted questions (before dedup) ─────────────
    predicted_questions: list[PredictedQuestion]

    # ── Evaluation + refinement (backtesting mode only) ───────────────────────
    # Provide ground_truth_questions (and ground_truth_qa_pairs for per-firm eval)
    # to activate the evaluate → refine loop.
    ground_truth_questions: list[str]           # plain question strings for cosine eval
    ground_truth_qa_pairs: list[dict[str, Any]] # v4 NEW: full Q&A with analyst_firm info
    evaluation_results: Optional[EvaluationResults]
    evaluation_history: list[EvaluationResults]
    refinement_iteration: int
    max_refinement_iterations: int
    hit_rate_target: float

    # ── Error handling ─────────────────────────────────────────────────────────
    error: Optional[str]
    node_errors: Annotated[list[str], operator.add] = []
