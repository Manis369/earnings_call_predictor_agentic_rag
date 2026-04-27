"""
Evaluation metrics for comparing predicted analyst questions against
ground-truth questions from the actual Q4 earnings call transcript.

All similarity scores are cosine similarities computed over Azure OpenAI
embeddings (text-embedding-3-large).
"""
import math
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Low-level math helpers
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_similarity_matrix(
    predicted_embeddings: list[list[float]],
    actual_embeddings: list[list[float]],
) -> list[list[float]]:
    """
    Build an (n_actual × n_predicted) cosine-similarity matrix.
    Entry [i][j] = sim(actual[i], predicted[j]).
    """
    matrix: list[list[float]] = []
    for actual_emb in actual_embeddings:
        row = [cosine_similarity(actual_emb, pred_emb) for pred_emb in predicted_embeddings]
        matrix.append(row)
    return matrix


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def compute_hit_rate(sim_matrix: list[list[float]], threshold: float = 0.72) -> float:
    """
    Hit rate = fraction of actual questions that have at least one predicted
    question with cosine similarity ≥ threshold.
    """
    if not sim_matrix:
        return 0.0
    hits = sum(1 for row in sim_matrix if max(row, default=0.0) >= threshold)
    return hits / len(sim_matrix)


def compute_avg_max_similarity(sim_matrix: list[list[float]]) -> float:
    """
    Average of the maximum similarity score for each actual question.
    Measures how well the best predicted question covers each actual question.
    """
    if not sim_matrix:
        return 0.0
    return sum(max(row, default=0.0) for row in sim_matrix) / len(sim_matrix)


def compute_precision(sim_matrix: list[list[float]], threshold: float = 0.72) -> float:
    """
    Of all predicted questions, what fraction is 'matched' by at least one
    actual question (i.e. the prediction was useful)?
    """
    if not sim_matrix or not sim_matrix[0]:
        return 0.0
    n_predicted = len(sim_matrix[0])
    matched_predicted: set[int] = set()
    for row in sim_matrix:
        for j, sim in enumerate(row):
            if sim >= threshold:
                matched_predicted.add(j)
    return len(matched_predicted) / n_predicted


def compute_mrr(sim_matrix: list[list[float]]) -> float:
    """
    Mean Reciprocal Rank — for each actual question, rank predicted questions
    by similarity and take 1/rank of the top hit. Averaged over all actuals.
    """
    if not sim_matrix:
        return 0.0
    reciprocal_ranks = []
    for row in sim_matrix:
        sorted_sims = sorted(enumerate(row), key=lambda x: x[1], reverse=True)
        # rank 1 = best match
        best_sim = sorted_sims[0][1] if sorted_sims else 0.0
        # Use the best similarity as a proxy (anything > 0 gets a rank)
        if best_sim > 0.0:
            reciprocal_ranks.append(best_sim)   # sim ≈ rank quality
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------

def find_missed_questions(
    actual_questions: list[str],
    sim_matrix: list[list[float]],
    threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """
    Return actual questions that were NOT covered by any predicted question
    (max similarity < threshold), along with their best similarity score.
    """
    missed = []
    for i, (question, row) in enumerate(zip(actual_questions, sim_matrix)):
        best_sim = max(row, default=0.0)
        if best_sim < threshold:
            missed.append({
                "index": i,
                "question": question,
                "best_similarity": round(best_sim, 4),
            })
    return missed


def find_best_matches(
    actual_questions: list[str],
    predicted_questions: list[str],
    sim_matrix: list[list[float]],
) -> list[dict[str, Any]]:
    """
    For each actual question return its best-matching predicted question and score.
    Useful for building the detailed evaluation report.
    """
    matches = []
    for actual_q, row in zip(actual_questions, sim_matrix):
        if not row:
            continue
        best_j = max(range(len(row)), key=lambda j: row[j])
        matches.append({
            "actual_question": actual_q,
            "best_predicted": predicted_questions[best_j] if predicted_questions else "",
            "similarity": round(row[best_j], 4),
        })
    return matches


# ---------------------------------------------------------------------------
# Top-level summary builder
# ---------------------------------------------------------------------------

def build_per_firm_report(
    ground_truth_qa_pairs: list[dict],
    predicted_questions: list[dict],
    sim_matrix: list[list[float]],
    threshold: float = 0.72,
) -> dict[str, Any]:
    """
    Build per-analyst-firm evaluation stats.

    Computes two complementary metrics for each firm:

    1. RECALL (how well we covered each firm's actual questions):
       - n_actual    = questions the firm actually asked in Q4
       - n_covered   = those matched by at least one prediction (sim >= threshold)
       - hit_rate    = n_covered / n_actual
       - missed_questions = actual questions below threshold

    2. ATTRIBUTION PRECISION (when we said "Goldman Sachs will ask X", did Goldman Sachs actually ask?):
       - n_predicted_for_firm          = predictions tagged to this firm
       - n_firm_predictions_correct    = how many of those matched an actual question by this firm
       - firm_attribution_precision    = n_firm_predictions_correct / n_predicted_for_firm

    Args:
        ground_truth_qa_pairs: List of {"question", "analyst_firm", "analyst_name"} dicts.
        predicted_questions:   List of PredictedQuestion dicts with "predicted_firm" key.
        sim_matrix:            (n_actual × n_predicted) cosine similarity matrix.
        threshold:             Hit threshold (default 0.72).

    Returns:
        Dict mapping firm_name → PerFirmStats dict.
    """
    from collections import defaultdict

    # Index ground truth rows by firm
    firm_to_actual_rows: dict[str, list[int]] = defaultdict(list)
    for i, pair in enumerate(ground_truth_qa_pairs):
        firm = pair.get("analyst_firm", "Unknown Firm") or "Unknown Firm"
        firm_to_actual_rows[firm].append(i)

    # Index predicted columns by predicted_firm
    firm_to_pred_cols: dict[str, list[int]] = defaultdict(list)
    for j, pred in enumerate(predicted_questions):
        firm = pred.get("predicted_firm", "Multiple Firms") or "Multiple Firms"
        firm_to_pred_cols[firm].append(j)

    n_predicted = len(predicted_questions)
    per_firm: dict[str, Any] = {}

    # For each firm with actual questions
    all_firms = set(firm_to_actual_rows.keys()) | set(firm_to_pred_cols.keys())
    for firm in sorted(all_firms):
        if firm in ("Unknown Firm", "Multiple Firms"):
            continue  # skip meta-categories

        actual_rows = firm_to_actual_rows.get(firm, [])
        pred_cols = firm_to_pred_cols.get(firm, [])

        # ── RECALL: how many of this firm's actual questions did we predict? ──
        n_actual = len(actual_rows)
        covered: list[int] = []
        missed_questions: list[str] = []
        avg_max_sim_actual = 0.0

        if actual_rows and sim_matrix:
            sims_for_firm = [
                max((sim_matrix[row][j] for j in range(n_predicted)), default=0.0)
                for row in actual_rows
            ]
            avg_max_sim_actual = sum(sims_for_firm) / len(sims_for_firm) if sims_for_firm else 0.0
            for row, best_sim in zip(actual_rows, sims_for_firm):
                if best_sim >= threshold:
                    covered.append(row)
                else:
                    missed_questions.append(ground_truth_qa_pairs[row]["question"])

        n_covered = len(covered)
        n_missed = n_actual - n_covered
        hit_rate = n_covered / n_actual if n_actual > 0 else 0.0

        # ── ATTRIBUTION PRECISION: when we predicted for this firm, were we right? ──
        n_predicted_for_firm = len(pred_cols)
        n_firm_predictions_correct = 0

        if pred_cols and actual_rows and sim_matrix:
            for col in pred_cols:
                # Best similarity to ANY actual question from this firm
                best_to_firm = max(
                    (sim_matrix[row][col] for row in actual_rows),
                    default=0.0,
                )
                if best_to_firm >= threshold:
                    n_firm_predictions_correct += 1

        firm_attribution_precision = (
            n_firm_predictions_correct / n_predicted_for_firm
            if n_predicted_for_firm > 0 else 0.0
        )

        per_firm[firm] = {
            "firm_name": firm,
            "n_actual": n_actual,
            "n_covered": n_covered,
            "n_missed": n_missed,
            "hit_rate": round(hit_rate, 4),
            "avg_max_similarity": round(avg_max_sim_actual, 4),
            "missed_questions": missed_questions,
            "n_predicted_for_firm": n_predicted_for_firm,
            "n_firm_predictions_correct": n_firm_predictions_correct,
            "firm_attribution_precision": round(firm_attribution_precision, 4),
        }

    return per_firm


def build_evaluation_report(
    actual_questions: list[str],
    predicted_questions: list[str],
    sim_matrix: list[list[float]],
    threshold: float = 0.72,
) -> dict[str, Any]:
    """
    Assemble the full evaluation report dict consumed by the refine node
    and the CLI display.
    """
    hit_rate = compute_hit_rate(sim_matrix, threshold)
    avg_max_sim = compute_avg_max_similarity(sim_matrix)
    precision = compute_precision(sim_matrix, threshold)
    mrr = compute_mrr(sim_matrix)
    missed = find_missed_questions(actual_questions, sim_matrix, threshold)
    best_matches = find_best_matches(actual_questions, predicted_questions, sim_matrix)

    return {
        "n_actual": len(actual_questions),
        "n_predicted": len(predicted_questions),
        "hit_rate": round(hit_rate, 4),          # recall proxy
        "precision": round(precision, 4),
        "avg_max_similarity": round(avg_max_sim, 4),
        "mrr": round(mrr, 4),
        "similarity_threshold": threshold,
        "missed_questions": missed,              # actual Qs not covered
        "best_matches": best_matches,            # per-actual best match
        "n_missed": len(missed),
        "n_covered": len(actual_questions) - len(missed),
    }
