"""
Ground-truth evaluator for the Earnings Call Question Predictor.

Workflow:
  1. Load the actual Q4 2025 earnings call transcript (ground truth).
  2. Extract the real analyst questions from it.
  3. Embed both the predicted questions and the actual questions.
  4. Build a cosine-similarity matrix (actual × predicted).
  5. Compute hit_rate, precision, avg_max_similarity, MRR, and missed questions.

The results feed back into the agentic pipeline (refine node) to close gaps.
"""
import logging
import re
from pathlib import Path
from typing import Any, Optional

from langchain_openai import AzureOpenAIEmbeddings

from config.settings import get_settings
from evaluation.metrics import build_evaluation_report, build_similarity_matrix

logger = logging.getLogger(__name__)


class GroundTruthEvaluator:
    """
    Compares predicted analyst questions against the actual questions
    from the Q4 2025 earnings call transcript.
    """

    def __init__(self):
        settings = get_settings()
        self._embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            api_key=settings.AZURE_OPENAI_API_KEY,
            azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_ground_truth(self, transcript_path: str | Path) -> list[str]:
        """
        Load a Q4 transcript file and extract the actual analyst questions from it.
        Supports .txt / .md / .pdf / .docx (same as LocalTranscriptLoader).

        Returns a deduplicated list of question strings.
        """
        path = Path(transcript_path)
        if not path.exists():
            raise FileNotFoundError(f"Ground-truth transcript not found: {path}")

        content = self._read_file(path)
        questions = self._extract_analyst_questions(content)

        if not questions:
            logger.warning(
                "No structured analyst questions found in '%s'. "
                "Falling back to heuristic sentence extraction.", path.name
            )
            questions = self._heuristic_question_extraction(content)

        logger.info(
            "Loaded %d ground-truth analyst questions from '%s'",
            len(questions), path.name,
        )
        return questions

    def load_ground_truth_with_firms(
        self,
        transcript_path: str | Path,
    ) -> list[dict]:
        """
        Load a Q4 transcript and return structured Q&A pairs with analyst firm info.

        Returns a list of dicts:
            [{"question": str, "analyst_firm": str, "analyst_name": str}, ...]

        Used by the per-firm evaluation in the evaluate_per_firm() method.
        Falls back to load_ground_truth() wrapped in plain dicts if structured
        extraction fails.
        """
        path = Path(transcript_path)
        if not path.exists():
            raise FileNotFoundError(f"Ground-truth transcript not found: {path}")

        content = self._read_file(path)

        from ingestion.transcript_parser import VendorTranscriptParser
        parser = VendorTranscriptParser()
        result = parser.parse(content)

        if result.qa_pairs:
            pairs = [
                {
                    "question": pair.question,
                    "analyst_firm": pair.analyst_firm,
                    "analyst_name": pair.analyst_name,
                }
                for pair in result.qa_pairs
                if len(pair.question) > 15
            ]
            logger.info(
                "Loaded %d ground-truth Q&A pairs with firm info from '%s'. "
                "Firms: %s",
                len(pairs),
                path.name,
                list({p["analyst_firm"] for p in pairs if p["analyst_firm"] != "Unknown Firm"}),
            )
            return pairs

        # Fallback: wrap plain question strings with unknown firm
        logger.warning(
            "Could not extract firm-attributed Q&A from '%s'. "
            "Per-firm evaluation will not have firm attribution.",
            path.name,
        )
        plain_questions = self.load_ground_truth(transcript_path)
        return [
            {"question": q, "analyst_firm": "Unknown Firm", "analyst_name": ""}
            for q in plain_questions
        ]

    def evaluate_per_firm(
        self,
        predicted_questions: list[dict],
        ground_truth_qa_pairs: list[dict],
        similarity_threshold: float = 0.72,
    ) -> dict[str, dict]:
        """
        Compute per-analyst-firm evaluation metrics.

        For each firm F that asked questions in ground truth:
          - Recall: fraction of F's actual questions matched by ANY prediction
          - Missed: actual questions from F not covered

        For each firm F that appears in predicted_questions (predicted_firm):
          - Attribution precision: fraction of predictions tagged to F that
            actually match a question F asked

        Args:
            predicted_questions:   List of PredictedQuestion dicts (from pipeline).
            ground_truth_qa_pairs: List of {"question", "analyst_firm", "analyst_name"} dicts.
            similarity_threshold:  Cosine similarity cutoff for a "hit".

        Returns:
            Dict mapping firm_name → PerFirmStats dict.
        """
        if not predicted_questions or not ground_truth_qa_pairs:
            return {}

        from collections import defaultdict
        from evaluation.metrics import build_per_firm_report, build_similarity_matrix

        # Embed everything at once
        pred_texts = [q.get("question", "") for q in predicted_questions]
        actual_texts = [p["question"] for p in ground_truth_qa_pairs]

        logger.info(
            "Per-firm eval: embedding %d predicted + %d actual questions …",
            len(pred_texts), len(actual_texts),
        )
        pred_embeddings = self._embeddings.embed_documents(pred_texts)
        actual_embeddings = self._embeddings.embed_documents(actual_texts)

        # Full (n_actual × n_predicted) similarity matrix
        sim_matrix = build_similarity_matrix(pred_embeddings, actual_embeddings)

        per_firm_stats = build_per_firm_report(
            ground_truth_qa_pairs=ground_truth_qa_pairs,
            predicted_questions=predicted_questions,
            sim_matrix=sim_matrix,
            threshold=similarity_threshold,
        )

        logger.info(
            "Per-firm evaluation complete for %d firms.", len(per_firm_stats)
        )
        return per_firm_stats

    def load_ground_truth_from_cosmos(
        self,
        ticker: str,
        quarter: str,
        year: str = "2025",
    ) -> list[str]:
        """
        Load actual analyst questions from a Cosmos DB transcript document.

        This is the preferred method when the Q4 transcript is already stored
        in Cosmos DB (e.g. after the earnings call has occurred).

        Args:
            ticker:  Company ticker, e.g. 'pep'.
            quarter: Quarter string, e.g. 'Q4' or '4'.
            year:    Year as a string, e.g. '2025'.

        Returns:
            Deduplicated list of analyst question strings.

        Raises:
            ValueError: if no matching Cosmos document is found.
        """
        from ingestion.cosmos_loader import CosmosTranscriptLoader

        logger.info(
            "Loading ground-truth transcript from Cosmos DB: ticker=%s quarter=%s year=%s",
            ticker, quarter, year,
        )
        loader = CosmosTranscriptLoader()
        content = loader.load_transcript_text(ticker=ticker, quarter=quarter, year=year)

        questions = self._extract_analyst_questions(content)
        if not questions:
            logger.warning(
                "No structured analyst questions found in Cosmos transcript "
                "%s %s %s. Falling back to heuristic extraction.",
                ticker, quarter, year,
            )
            questions = self._heuristic_question_extraction(content)

        logger.info(
            "Loaded %d ground-truth analyst questions from Cosmos (%s %s %s).",
            len(questions), ticker, quarter, year,
        )
        return questions

    def evaluate(
        self,
        predicted_questions: list[dict[str, Any]],
        actual_questions: list[str],
        similarity_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """
        Compare predicted questions against actual (ground-truth) questions.

        Args:
            predicted_questions: List of PredictedQuestion dicts from the pipeline.
            actual_questions:    List of raw question strings extracted from Q4 transcript.
            similarity_threshold: Cosine-similarity cutoff to count a prediction as a 'hit'.

        Returns:
            Evaluation report dict with metrics + missed/matched details.
        """
        if not predicted_questions or not actual_questions:
            logger.warning(
                "Cannot evaluate: %d predicted, %d actual",
                len(predicted_questions), len(actual_questions),
            )
            return {
                "n_actual": len(actual_questions),
                "n_predicted": len(predicted_questions),
                "hit_rate": 0.0,
                "precision": 0.0,
                "avg_max_similarity": 0.0,
                "mrr": 0.0,
                "similarity_threshold": similarity_threshold,
                "missed_questions": [],
                "best_matches": [],
                "n_missed": len(actual_questions),
                "n_covered": 0,
            }

        pred_texts = [q.get("question", "") for q in predicted_questions]

        logger.info(
            "Embedding %d predicted + %d actual questions for evaluation …",
            len(pred_texts), len(actual_questions),
        )

        # Embed all texts in two batches
        pred_embeddings = self._embeddings.embed_documents(pred_texts)
        actual_embeddings = self._embeddings.embed_documents(actual_questions)

        sim_matrix = build_similarity_matrix(pred_embeddings, actual_embeddings)

        report = build_evaluation_report(
            actual_questions=actual_questions,
            predicted_questions=pred_texts,
            sim_matrix=sim_matrix,
            threshold=similarity_threshold,
        )

        logger.info(
            "Evaluation complete │ hit_rate=%.1f%% │ precision=%.1f%% │ avg_sim=%.3f │ missed=%d/%d",
            report["hit_rate"] * 100,
            report["precision"] * 100,
            report["avg_max_similarity"],
            report["n_missed"],
            report["n_actual"],
        )
        return report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_file(path: Path) -> str:
        """
        Extract text from a transcript file.
        For PDFs, uses Azure Document Intelligence when configured (required
        for 'Print to PDF' documents), falls back to pypdf otherwise.
        """
        suffix = path.suffix.lower()
        if suffix in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".pdf":
            from ingestion.document_intelligence_loader import extract_pdf_text
            return extract_pdf_text(path)
        if suffix in (".docx", ".doc"):
            try:
                from docx import Document as DocxDocument
                doc = DocxDocument(str(path))
                return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except ImportError:
                raise ImportError("python-docx is required: pip install python-docx")
        return path.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _extract_analyst_questions(content: str) -> list[str]:
        """
        Extract analyst questions using VendorTranscriptParser (handles real-world
        Refinitiv/S&P/Bloomberg transcript format with bold speaker headings).
        Falls back to markdown-pattern regex, then heuristic sentence extraction.
        """
        from ingestion.transcript_parser import VendorTranscriptParser

        # Try vendor format first (Refinitiv / Print-to-PDF transcripts)
        parser = VendorTranscriptParser()
        result = parser.parse(content)
        if result.analyst_questions:
            logger.info(
                "VendorTranscriptParser extracted %d ground-truth questions.",
                len(result.analyst_questions),
            )
            return result.analyst_questions

        # Try legacy markdown format
        md_pattern = re.compile(
            r"\*\*Analyst\s*\(([^,]+),\s*([^)]+)\)\s*:\*\*\s*(.*?)"
            r"(?=\*\*(?:Analyst|Management|Operator)|$)",
            re.DOTALL | re.IGNORECASE,
        )
        questions = []
        for match in md_pattern.finditer(content):
            text = match.group(3).strip()
            if len(text) > 800:
                text = text[:800].rsplit(".", 1)[0] + "."
            if text and len(text) > 15:
                questions.append(text)
        if questions:
            return questions

        # Last resort: heuristic sentence extraction
        return GroundTruthEvaluator._heuristic_question_extraction(content)

    @staticmethod
    def _heuristic_question_extraction(content: str) -> list[str]:
        """
        Last-resort fallback: extract sentences ending with '?'.
        Works on any plain-text transcript without known structure.
        """
        sentences = re.split(r"(?<=[.?!])\s+", content)
        questions = []
        for sent in sentences:
            sent = sent.strip()
            if sent.endswith("?") and len(sent) > 25:
                questions.append(sent)

        seen: set[str] = set()
        deduped = []
        for q in questions:
            key = q.lower()[:80]
            if key not in seen:
                seen.add(key)
                deduped.append(q)
        return deduped[:60]
