"""
LangGraph workflow for the Earnings Call Question Prediction pipeline (v4).

v4 graph (prediction mode — no ground truth):

  START
    ├──► analyze_press_release         (parallel)
    └──► compare_press_releases        (parallel — NEW)
              ↓ (fan-in: both must complete)
    ├──► retrieve_historical_questions   (parallel)
    ├──► retrieve_competitor_questions   (parallel)
    └──► analyze_pr_transcript_pairs     (parallel — CORE NEW: learns PR→Q mappings)
              ↓ (fan-in: all three must complete)
         build_analyst_firm_profiles     (NEW)
              ↓
         analyze_patterns
              ↓
         synthesize_predicted_questions
              ↓
         deduplicate_and_rank            (NEW)
              ↓
            END

v4 graph (backtesting mode — with ground truth):
  ... same as above up to deduplicate_and_rank, then:
         evaluate_predictions ──┐
               ↑                │ hit_rate < target AND iterations left
         refine_predictions ◄───┘
               │
               └─► evaluate_predictions ─── hit_rate OK or max iters ──► END
"""
import logging
from typing import Any, Literal, Optional
from pathlib import Path

from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .nodes import (
    analyze_press_release,
    compare_press_releases,
    retrieve_historical_questions,
    retrieve_competitor_questions,
    analyze_pr_transcript_pairs,
    build_analyst_firm_profiles,
    analyze_patterns,
    synthesize_predicted_questions,
    deduplicate_and_rank,
    evaluate_predictions,
    refine_predictions,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_REFINEMENT_ITERATIONS = 2
DEFAULT_HIT_RATE_TARGET = 0.70


# ---------------------------------------------------------------------------
# Conditional edge: should we refine or are we done?  (unchanged from v3)
# ---------------------------------------------------------------------------
def _should_refine(state: AgentState) -> Literal["refine_predictions", "__end__"]:
    """
    After evaluate_predictions, decide whether another refinement cycle is needed.

    Continue refining if:
      - Ground truth questions were provided
      - Current hit_rate < target
      - Refinement iterations remaining
      - There are missed questions to work on
    """
    ground_truth = state.get("ground_truth_questions", [])
    if not ground_truth:
        return "__end__"

    eval_results = state.get("evaluation_results") or {}
    hit_rate = eval_results.get("hit_rate", 0.0)
    hit_rate_target = state.get("hit_rate_target", DEFAULT_HIT_RATE_TARGET)
    current_iter = state.get("refinement_iteration", 0)
    max_iters = state.get("max_refinement_iterations", DEFAULT_MAX_REFINEMENT_ITERATIONS)
    n_missed = eval_results.get("n_missed", 0)

    if hit_rate >= hit_rate_target:
        logger.info(
            "Hit rate %.1f%% >= target %.1f%% — stopping refinement.",
            hit_rate * 100, hit_rate_target * 100,
        )
        return "__end__"

    if current_iter >= max_iters:
        logger.info("Reached max refinement iterations (%d) — stopping.", max_iters)
        return "__end__"

    if n_missed == 0:
        logger.info("No missed questions remain — stopping refinement.")
        return "__end__"

    logger.info(
        "Hit rate %.1f%% < target %.1f%% | iteration %d/%d | missed=%d → refining …",
        hit_rate * 100, hit_rate_target * 100, current_iter, max_iters, n_missed,
    )
    return "refine_predictions"


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

def build_prediction_graph(with_evaluation: bool = False) -> StateGraph:
    """
    Construct and compile the v4 LangGraph state machine.

    v4 improvements over v3:
      - Phase 1 is now parallel: analyze_press_release + compare_press_releases run concurrently
      - Phase 2 is now parallel: retrieve_historical + retrieve_competitor run concurrently
      - New node: build_analyst_firm_profiles (after retrieval fan-in)
      - New node: deduplicate_and_rank (before evaluation or END)
      - Delta probe areas feed into retrieval queries for richer results

    Args:
        with_evaluation: If True, wire in the evaluate → refine loop (backtesting mode).
                         Set automatically by run_prediction_pipeline() based on
                         whether ground_truth_questions are present.

    Returns a compiled graph ready to invoke.
    """
    workflow = StateGraph(AgentState)

    # ── Phase 1: Press release analysis (PARALLEL) ─────────────────────────────
    workflow.add_node("analyze_press_release", analyze_press_release)
    workflow.add_node("compare_press_releases", compare_press_releases)

    # Both start immediately from START
    workflow.add_edge(START, "analyze_press_release")
    workflow.add_edge(START, "compare_press_releases")

    # ── Phase 2: Retrieval + PR×Transcript mapping (PARALLEL, fan-in from Phase 1) ──
    workflow.add_node("retrieve_historical_questions", retrieve_historical_questions)
    workflow.add_node("retrieve_competitor_questions", retrieve_competitor_questions)
    workflow.add_node("analyze_pr_transcript_pairs", analyze_pr_transcript_pairs)

    # All three Phase-2 nodes wait for BOTH Phase 1 nodes to complete
    workflow.add_edge(
        ["analyze_press_release", "compare_press_releases"],
        "retrieve_historical_questions",
    )
    workflow.add_edge(
        ["analyze_press_release", "compare_press_releases"],
        "retrieve_competitor_questions",
    )
    workflow.add_edge(
        ["analyze_press_release", "compare_press_releases"],
        "analyze_pr_transcript_pairs",
    )

    # ── Phase 3: Firm profiling (fan-in from ALL three Phase-2 nodes) ─────────
    workflow.add_node("build_analyst_firm_profiles", build_analyst_firm_profiles)

    workflow.add_edge(
        [
            "retrieve_historical_questions",
            "retrieve_competitor_questions",
            "analyze_pr_transcript_pairs",
        ],
        "build_analyst_firm_profiles",
    )

    # ── Phase 4: Pattern analysis and synthesis (sequential) ──────────────────
    workflow.add_node("analyze_patterns", analyze_patterns)
    workflow.add_node("synthesize_predicted_questions", synthesize_predicted_questions)
    workflow.add_node("deduplicate_and_rank", deduplicate_and_rank)

    workflow.add_edge("build_analyst_firm_profiles", "analyze_patterns")
    workflow.add_edge("analyze_patterns", "synthesize_predicted_questions")
    workflow.add_edge("synthesize_predicted_questions", "deduplicate_and_rank")

    if with_evaluation:
        # ── Phase 5 (backtesting): Evaluate → refine loop ──────────────────────
        workflow.add_node("evaluate_predictions", evaluate_predictions)
        workflow.add_node("refine_predictions", refine_predictions)

        workflow.add_edge("deduplicate_and_rank", "evaluate_predictions")
        workflow.add_edge("refine_predictions", "evaluate_predictions")

        workflow.add_conditional_edges(
            "evaluate_predictions",
            _should_refine,
            {
                "refine_predictions": "refine_predictions",
                "__end__": END,
            },
        )
    else:
        workflow.add_edge("deduplicate_and_rank", END)

    compiled = workflow.compile()
    logger.info(
        "v4 prediction graph compiled (with_evaluation=%s, parallel_phase1=True, parallel_phase2=True).",
        with_evaluation,
    )
    return compiled


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def run_prediction_pipeline(
    press_release_text: str,
    company_name: str,
    quarter: str,
    year: int,
    press_release_history: Optional[list[dict]] = None,
    ground_truth_path: Optional[str | Path] = None,
    ground_truth_ticker: Optional[str] = None,
    ground_truth_quarter: Optional[str] = None,
    ground_truth_year: str = "2025",
    max_refinement_iterations: int = DEFAULT_MAX_REFINEMENT_ITERATIONS,
    hit_rate_target: float = DEFAULT_HIT_RATE_TARGET,
) -> dict[str, Any]:
    """
    Run the full v4 prediction pipeline and return results.

    v4 additions:
      - press_release_history: list of {"quarter", "year", "text"} dicts for Q1-Q3 press
        releases. When provided, the compare_press_releases node runs a delta analysis to
        identify what changed quarter-over-quarter — the primary driver of analyst questions.
        If omitted, the delta node gracefully no-ops (pipeline still works without it).

    Ground-truth transcript can be supplied in two mutually exclusive ways:
      • ground_truth_path   – path to a local .pdf / .txt / .md / .docx file
      • ground_truth_ticker + ground_truth_quarter – loads directly from Cosmos DB

    When either is provided the pipeline runs in backtesting mode:
    the evaluate → refine loop activates to improve predictions against actual analyst questions.

    Args:
        press_release_text:       Full text of the Q4 press release.
        company_name:             Company name (e.g. "ADM").
        quarter:                  e.g. "Q4"
        year:                     e.g. 2025
        press_release_history:    Q1-Q3 press release texts for delta analysis (v4 NEW).
        ground_truth_path:        Local file path to the actual Q4 transcript.
        ground_truth_ticker:      Ticker for Cosmos-based GT loading (e.g. "ADM").
        ground_truth_quarter:     Quarter for Cosmos-based GT loading (e.g. "Q4").
        ground_truth_year:        Year string for Cosmos-based GT loading.
        max_refinement_iterations: Maximum refinement cycles (default 2).
        hit_rate_target:          Stop early when hit_rate >= this value (default 0.70).

    Returns:
        A dict with:
          predicted_questions        – final deduplicated, ranked list of PredictedQuestion dicts
          press_release_analysis     – extracted topics/metrics/concerns from Q4 PR
          press_release_delta        – delta analysis vs prior quarters (None if no history)
          analyst_firm_profiles      – per-firm behavioural profiles built from history
          patterns                   – recurring patterns from history
          hot_topics                 – trending topics
          evaluation_results         – latest eval metrics (None if no ground truth)
          evaluation_history         – metrics per iteration list
          historical_questions_count – number of own-company Q&A retrieved
          competitor_questions_count – number of competitor Q&A retrieved
          node_errors                – non-fatal errors encountered
    """
    # ── Load ground-truth questions ───────────────────────────────────────────
    ground_truth_questions: list[str] = []
    ground_truth_qa_pairs: list[dict] = []   # v4: full Q&A with analyst_firm info

    if ground_truth_path:
        from evaluation.evaluator import GroundTruthEvaluator
        evaluator = GroundTruthEvaluator()
        # Load both plain strings (for cosine eval) and structured pairs (for per-firm eval)
        ground_truth_qa_pairs = evaluator.load_ground_truth_with_firms(ground_truth_path)
        ground_truth_questions = [p["question"] for p in ground_truth_qa_pairs]
        logger.info(
            "Ground-truth loaded from file: %d analyst questions (%d with firm info).",
            len(ground_truth_questions),
            sum(1 for p in ground_truth_qa_pairs if p.get("analyst_firm") not in ("Unknown Firm", "", None)),
        )
    elif ground_truth_ticker and ground_truth_quarter:
        from evaluation.evaluator import GroundTruthEvaluator
        evaluator = GroundTruthEvaluator()
        try:
            ground_truth_questions = evaluator.load_ground_truth_from_cosmos(
                ticker=ground_truth_ticker,
                quarter=ground_truth_quarter,
                year=ground_truth_year,
            )
            # Wrap plain strings into minimal dicts for per-firm eval (firm unknown from Cosmos)
            ground_truth_qa_pairs = [
                {"question": q, "analyst_firm": "Unknown Firm", "analyst_name": ""}
                for q in ground_truth_questions
            ]
            logger.info(
                "Ground-truth loaded from Cosmos (%s %s %s): %d analyst questions.",
                ground_truth_ticker, ground_truth_quarter, ground_truth_year,
                len(ground_truth_questions),
            )
        except Exception as exc:
            logger.warning(
                "Could not load ground-truth from Cosmos (%s %s %s): %s. "
                "Continuing without evaluation loop.",
                ground_truth_ticker, ground_truth_quarter, ground_truth_year, exc,
            )

    with_evaluation = bool(ground_truth_questions)

    logger.info(
        "Starting v4 prediction pipeline | company=%s | %s %d | eval=%s | history_prs=%d",
        company_name, quarter, year, with_evaluation,
        len(press_release_history) if press_release_history else 0,
    )

    initial_state: AgentState = {
        "press_release_text": press_release_text,
        "company_name": company_name,
        "quarter": quarter,
        "year": year,
        # v4 NEW: historical press releases for delta analysis and PR×transcript mapping
        "press_release_history": press_release_history or [],
        # Node outputs (initialised empty)
        "press_release_analysis": None,
        "press_release_delta": None,
        "historical_questions": [],
        "competitor_questions": [],
        "pr_to_question_patterns": [],       # v4 NEW: learned PR→Q mappings from Q1-Q3
        "analyst_firm_profiles": {},
        "patterns": [],
        "hot_topics": [],
        "predicted_questions": [],
        # Evaluation + refinement
        "ground_truth_questions": ground_truth_questions,
        "ground_truth_qa_pairs": ground_truth_qa_pairs,  # v4 NEW: for per-firm eval
        "evaluation_results": None,
        "evaluation_history": [],
        "refinement_iteration": 0,
        "max_refinement_iterations": max_refinement_iterations,
        "hit_rate_target": hit_rate_target,
        # Errors
        "error": None,
        "node_errors": [],
    }

    graph = build_prediction_graph(with_evaluation=with_evaluation)
    final_state = graph.invoke(initial_state)

    eval_results = final_state.get("evaluation_results")
    n_predicted = len(final_state.get("predicted_questions", []))
    logger.info(
        "Pipeline complete | questions=%d | errors=%d | hit_rate=%s",
        n_predicted,
        len(final_state.get("node_errors", [])),
        f"{eval_results['hit_rate']:.1%}" if eval_results else "N/A",
    )

    return {
        "predicted_questions": final_state.get("predicted_questions", []),
        "press_release_analysis": final_state.get("press_release_analysis", {}),
        "press_release_delta": final_state.get("press_release_delta"),
        "analyst_firm_profiles": final_state.get("analyst_firm_profiles", {}),
        "patterns": final_state.get("patterns", []),
        "hot_topics": final_state.get("hot_topics", []),
        "evaluation_results": eval_results,
        "evaluation_history": final_state.get("evaluation_history", []),
        "historical_questions_count": len(final_state.get("historical_questions", [])),
        "competitor_questions_count": len(final_state.get("competitor_questions", [])),
        "node_errors": final_state.get("node_errors", []),
    }
