"""
LangGraph node implementations for the Earnings Call Question Prediction pipeline (v4).

v4 node execution order (with parallelism):
  [parallel]  1a. analyze_press_release   – LLM extracts topics/metrics/concerns from Q4 PR
              1b. compare_press_releases  – LLM diffs Q4 PR vs Q1-Q3 PRs (NEW)
  [parallel]  2.  retrieve_historical     – Vector search for own company's past Q&A
              3.  retrieve_competitor     – Vector search for competitor Q&A
              4.  build_analyst_firm_profiles – Builds per-firm behavioural profiles (NEW)
              5.  analyze_patterns        – LLM identifies recurring themes (enhanced with delta)
              6.  synthesize_questions    – LLM generates per-firm predicted questions (enhanced)
              7.  deduplicate_and_rank    – Removes semantic duplicates, re-ranks (NEW)
  [optional]  8.  evaluate_predictions   – Embedding-based scoring vs ground-truth transcript
  [optional]  9.  refine_predictions     – LLM closes gaps found by evaluation (loops back to 8)
"""
import json
import logging
from collections import defaultdict
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from config.settings import get_settings
from retrieval.azure_search import AzureSearchClient
from .state import AgentState
from .prompts import (
    PRESS_RELEASE_ANALYSIS_SYSTEM,
    PRESS_RELEASE_ANALYSIS_HUMAN,
    COMPARE_PR_ANALYSIS_SYSTEM,
    COMPARE_PR_ANALYSIS_HUMAN,
    PR_TRANSCRIPT_MAPPING_SYSTEM,
    PR_TRANSCRIPT_MAPPING_HUMAN,
    ANALYST_FIRM_PROFILE_SYSTEM,
    ANALYST_FIRM_PROFILE_HUMAN,
    PATTERN_ANALYSIS_SYSTEM,
    PATTERN_ANALYSIS_HUMAN,
    QUESTION_SYNTHESIS_SYSTEM,
    QUESTION_SYNTHESIS_HUMAN,
    REFINEMENT_SYSTEM,
    REFINEMENT_HUMAN,
)

logger = logging.getLogger(__name__)

# Cosine similarity threshold above which two predicted questions are considered duplicates.
DEDUP_SIMILARITY_THRESHOLD = 0.88


def _get_llm() -> AzureChatOpenAI:
    settings = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_key=settings.AZURE_OPENAI_API_KEY,
        azure_deployment=settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
        temperature=0.1,
        max_tokens=4096,
    )


def _get_embeddings() -> AzureOpenAIEmbeddings:
    settings = get_settings()
    return AzureOpenAIEmbeddings(
        azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
        api_key=settings.AZURE_OPENAI_API_KEY,
        azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
        api_version=settings.AZURE_OPENAI_API_VERSION,
    )


def _parse_json_response(raw: str, node_name: str) -> Any:
    """Robustly parse JSON from LLM output, stripping markdown fences if present."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("[%s] JSON parse error: %s\nRaw: %s", node_name, exc, raw[:500])
        raise ValueError(f"[{node_name}] Failed to parse LLM JSON response: {exc}") from exc


def _confidence_rank(q: dict) -> int:
    """Return sort key for confidence: High=0, Medium=1, Low=2."""
    return {"High": 0, "Medium": 1, "Low": 2}.get(q.get("confidence", "Low"), 2)


# ---------------------------------------------------------------------------
# Node 1a: Press Release Analyzer  (unchanged logic from v3)
# Runs in parallel with compare_press_releases.
# ---------------------------------------------------------------------------
def analyze_press_release(state: AgentState) -> dict:
    """
    Analyse the Q4 press release with GPT-4o to extract key topics,
    financial metrics, notable changes, concerns, and search queries.
    """
    logger.info("NODE: analyze_press_release")
    errors = list(state.get("node_errors", []))

    try:
        llm = _get_llm()
        pr_text = state["press_release_text"].strip()
        if not pr_text:
            raise ValueError(
                "press_release_text is empty. "
                "Ensure the PDF was extracted via Azure Document Intelligence."
            )
        prompt = PRESS_RELEASE_ANALYSIS_HUMAN.format(
            company_name=state["company_name"],
            quarter=state["quarter"],
            year=state["year"],
            press_release_text=pr_text[:15000],
        )
        response = llm.invoke([
            SystemMessage(content=PRESS_RELEASE_ANALYSIS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        analysis = _parse_json_response(response.content, "analyze_press_release")
        logger.info(
            "Press release analysis complete. Topics: %d, Queries: %d",
            len(analysis.get("key_topics", [])),
            len(analysis.get("search_queries", [])),
        )
        return {"press_release_analysis": analysis, "node_errors": errors}

    except Exception as exc:
        logger.error("analyze_press_release failed: %s", exc)
        errors.append(f"analyze_press_release: {exc}")
        fallback = {
            "key_topics": ["financial performance", "revenue", "margins", "guidance"],
            "financial_metrics": [],
            "notable_changes": [],
            "concerns": [],
            "search_queries": [
                "revenue growth outlook", "margin guidance", "earnings per share",
                "capital expenditure", "competitive landscape",
            ],
        }
        return {"press_release_analysis": fallback, "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 1b: Press Release Delta Analyzer  (v4 NEW)
# Runs in parallel with analyze_press_release.
# ---------------------------------------------------------------------------
def compare_press_releases(state: AgentState) -> dict:
    """
    Compare the Q4 press release against Q1-Q3 press releases to identify
    material changes that analysts are likely to probe.

    Requires press_release_history to be populated in the initial state.
    Gracefully no-ops if no historical PRs are available.
    """
    logger.info("NODE: compare_press_releases")
    errors = list(state.get("node_errors", []))

    history = state.get("press_release_history", [])
    if not history:
        logger.info(
            "No historical press releases provided — skipping delta analysis. "
            "Add Q1-Q3 press releases to data/press_releases/historical/ for richer predictions."
        )
        return {
            "press_release_delta": {
                "new_metrics": [],
                "significantly_changed": [],
                "omitted_topics": [],
                "language_shifts": [],
                "analyst_probe_areas": [],
                "delta_summary": "No prior quarter press releases provided for comparison.",
            },
            "node_errors": errors,
        }

    try:
        llm = _get_llm()
        current_pr = state["press_release_text"].strip()[:12000]

        historical_sections = []
        for entry in sorted(history, key=lambda x: x.get("quarter", "")):
            q = entry.get("quarter", "?")
            y = entry.get("year", "?")
            text = entry.get("text", "").strip()[:6000]
            historical_sections.append(f"--- {q} {y} ---\n{text}")
        historical_prs_text = "\n\n".join(historical_sections)

        prompt = COMPARE_PR_ANALYSIS_HUMAN.format(
            company_name=state["company_name"],
            quarter=state["quarter"],
            year=state["year"],
            current_pr_text=current_pr,
            historical_prs_text=historical_prs_text,
        )
        response = llm.invoke([
            SystemMessage(content=COMPARE_PR_ANALYSIS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        delta = _parse_json_response(response.content, "compare_press_releases")

        logger.info(
            "Delta analysis complete. New metrics: %d, Changed: %d, Omitted: %d, Probe areas: %d",
            len(delta.get("new_metrics", [])),
            len(delta.get("significantly_changed", [])),
            len(delta.get("omitted_topics", [])),
            len(delta.get("analyst_probe_areas", [])),
        )
        return {"press_release_delta": delta, "node_errors": errors}

    except Exception as exc:
        logger.error("compare_press_releases failed: %s", exc)
        errors.append(f"compare_press_releases: {exc}")
        return {
            "press_release_delta": {
                "new_metrics": [],
                "significantly_changed": [],
                "omitted_topics": [],
                "language_shifts": [],
                "analyst_probe_areas": [],
                "delta_summary": f"Delta analysis failed: {exc}",
            },
            "node_errors": errors,
        }


# ---------------------------------------------------------------------------
# Node 2: Historical Question Retriever  (v4 enhanced: also queries delta probes)
# Runs in parallel with retrieve_competitor_questions.
# ---------------------------------------------------------------------------
def retrieve_historical_questions(state: AgentState) -> dict:
    """
    Retrieve similar Q&A pairs from own company's past earnings calls.
    v4: also uses delta probe areas as additional search queries.
    """
    logger.info("NODE: retrieve_historical_questions")
    errors = list(state.get("node_errors", []))
    settings = get_settings()

    try:
        analysis = state.get("press_release_analysis", {})
        search_queries = analysis.get("search_queries", [])
        key_topics = analysis.get("key_topics", [])
        if not search_queries:
            search_queries = key_topics[:5]

        delta = state.get("press_release_delta") or {}
        delta_probes = delta.get("analyst_probe_areas", [])
        combined_queries = list(dict.fromkeys(search_queries + delta_probes))[:10]

        embeddings = _get_embeddings()
        search_client = AzureSearchClient()
        all_results: list[dict] = []
        seen_ids: set = set()

        for query in combined_queries:
            query_embedding = embeddings.embed_query(query)
            results = search_client.search_qa_pairs(
                query_text=query,
                query_embedding=query_embedding,
                top_k=settings.TOP_K_RESULTS,
                source_type="own_company",
            )
            for r in results:
                if r.get("id") not in seen_ids:
                    seen_ids.add(r.get("id"))
                    all_results.append(r)

        logger.info("Retrieved %d unique historical Q&A pairs from own company", len(all_results))
        return {"historical_questions": all_results, "node_errors": errors}

    except Exception as exc:
        logger.error("retrieve_historical_questions failed: %s", exc)
        errors.append(f"retrieve_historical_questions: {exc}")
        return {"historical_questions": [], "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 3: Competitor Question Retriever  (v4 enhanced: also queries delta probes)
# Runs in parallel with retrieve_historical_questions.
# ---------------------------------------------------------------------------
def retrieve_competitor_questions(state: AgentState) -> dict:
    """
    Retrieve similar Q&A pairs from competitor earnings calls.
    v4: also uses delta probe areas as additional search queries.
    """
    logger.info("NODE: retrieve_competitor_questions")
    errors = list(state.get("node_errors", []))
    settings = get_settings()

    try:
        analysis = state.get("press_release_analysis", {})
        search_queries = analysis.get("search_queries", [])
        key_topics = analysis.get("key_topics", [])
        if not search_queries:
            search_queries = key_topics[:5]

        delta = state.get("press_release_delta") or {}
        delta_probes = delta.get("analyst_probe_areas", [])
        combined_queries = list(dict.fromkeys(search_queries + delta_probes))[:10]

        embeddings = _get_embeddings()
        search_client = AzureSearchClient()
        all_results: list[dict] = []
        seen_ids: set = set()

        for query in combined_queries:
            query_embedding = embeddings.embed_query(query)
            results = search_client.search_qa_pairs(
                query_text=query,
                query_embedding=query_embedding,
                top_k=settings.TOP_K_RESULTS,
                source_type="competitor",
            )
            for r in results:
                if r.get("id") not in seen_ids:
                    seen_ids.add(r.get("id"))
                    all_results.append(r)

        logger.info("Retrieved %d unique competitor Q&A pairs", len(all_results))
        return {"competitor_questions": all_results, "node_errors": errors}

    except Exception as exc:
        logger.error("retrieve_competitor_questions failed: %s", exc)
        errors.append(f"retrieve_competitor_questions: {exc}")
        return {"competitor_questions": [], "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 3b: PR x Transcript Pair Analyzer  (v4 CORE NEW)
# Runs in parallel with retrieve_historical_questions and retrieve_competitor_questions.
# This is the KEY learning step: for each historical quarter, compare the press
# release with the actual transcript Q&A to learn PR→analyst-question mappings.
# ---------------------------------------------------------------------------
def analyze_pr_transcript_pairs(state: AgentState) -> dict:
    """
    For each quarter in press_release_history (Q1-Q3), pair the press release text
    with the actual earnings call transcript and ask GPT-4o to map which specific
    PR disclosures triggered which analyst questions from which firms.

    The resulting pr_to_question_patterns serve as the PRIMARY signal in the
    synthesize_predicted_questions node: "when Q4 PR says X, analyst firm Y will
    ask about Z — because that's exactly what happened in Q1-Q3."

    Gracefully no-ops if no press_release_history or no local transcripts found.
    """
    logger.info("NODE: analyze_pr_transcript_pairs")
    errors = list(state.get("node_errors", []))
    patterns: list[dict] = []

    pr_history = state.get("press_release_history", [])
    if not pr_history:
        logger.info(
            "No historical press releases in state — skipping PR×transcript mapping. "
            "Add Q1-Q3 press releases to data/press_releases/historical/ for this signal."
        )
        return {"pr_to_question_patterns": [], "node_errors": errors}

    try:
        from ingestion.local_transcript_loader import LocalTranscriptLoader
        from ingestion.transcript_parser import VendorTranscriptParser

        loader = LocalTranscriptLoader()
        own_docs = loader.load_own_company()

        # Build mapping (quarter_upper, year_int) → transcript text
        transcript_map: dict[tuple[str, int], str] = {}
        for doc in own_docs:
            q = doc.metadata.get("quarter", "").upper()
            y = doc.metadata.get("year", 0)
            if q and y:
                transcript_map[(q, y)] = doc.page_content

        if not transcript_map:
            logger.warning(
                "No own-company transcripts found in %s/own_company/. "
                "Cannot build PR→Q mappings. Run transcript ingestion first.",
                loader._root,
            )
            return {"pr_to_question_patterns": [], "node_errors": errors}

        llm = _get_llm()
        parser = VendorTranscriptParser()

        for pr_entry in pr_history:
            quarter = str(pr_entry.get("quarter", "")).upper()
            year = int(pr_entry.get("year", 0))
            pr_text = pr_entry.get("text", "").strip()

            if not pr_text:
                logger.warning("Empty PR text for %s %d — skipping.", quarter, year)
                continue

            transcript_text = transcript_map.get((quarter, year))
            if not transcript_text:
                logger.warning(
                    "No transcript found for %s %d — cannot build PR→Q mapping for this quarter.",
                    quarter, year,
                )
                continue

            # Parse transcript → structured Q&A pairs with analyst firm attribution
            parse_result = parser.parse(transcript_text)
            if not parse_result.qa_pairs:
                logger.warning(
                    "VendorTranscriptParser extracted 0 Q&A pairs from %s %d transcript.",
                    quarter, year,
                )
                continue

            # Format Q&A pairs as text for the LLM (cap at 40 pairs for token budget)
            qa_lines = []
            for pair in parse_result.qa_pairs[:40]:
                qa_lines.append(
                    f"[{pair.analyst_firm} | {pair.analyst_name}]\n"
                    f"Q: {pair.question[:500]}\n"
                    f"A: {pair.answer[:300]}"
                )
            qa_pairs_text = "\n\n".join(qa_lines)

            prompt = PR_TRANSCRIPT_MAPPING_HUMAN.format(
                company_name=state["company_name"],
                quarter=quarter,
                year=year,
                pr_text=pr_text[:10000],
                qa_pairs_text=qa_pairs_text,
            )
            try:
                response = llm.invoke([
                    SystemMessage(content=PR_TRANSCRIPT_MAPPING_SYSTEM),
                    HumanMessage(content=prompt),
                ])
                mapping = _parse_json_response(
                    response.content,
                    f"analyze_pr_transcript_pairs_{quarter}_{year}",
                )
                mapping.setdefault("quarter", quarter)
                mapping.setdefault("year", year)
                patterns.append(mapping)
                logger.info(
                    "PR→Q mapping complete: %s %d | %d mappings | %d key triggers",
                    quarter, year,
                    len(mapping.get("pr_to_question_mappings", [])),
                    len(mapping.get("key_pr_triggers", [])),
                )
            except Exception as exc:
                logger.error(
                    "PR×transcript LLM call failed for %s %d: %s", quarter, year, exc
                )
                errors.append(f"analyze_pr_transcript_pairs_{quarter}_{year}: {exc}")

        logger.info(
            "PR×transcript mapping complete: %d quarters processed, %d successful mappings.",
            len(pr_history), len(patterns),
        )
        return {"pr_to_question_patterns": patterns, "node_errors": errors}

    except Exception as exc:
        logger.error("analyze_pr_transcript_pairs failed: %s", exc)
        errors.append(f"analyze_pr_transcript_pairs: {exc}")
        return {"pr_to_question_patterns": [], "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 4: Analyst Firm Profile Builder  (v4 NEW)
# Runs after both retrieval nodes complete.
# ---------------------------------------------------------------------------
def build_analyst_firm_profiles(state: AgentState) -> dict:
    """
    Build per-firm behavioural profiles from historical Q&A pairs.

    Groups historical questions by analyst firm, then uses GPT-4o to
    identify each firm's signature topics, question style, and focus areas.
    Firms with fewer than 2 historical questions are skipped.
    """
    logger.info("NODE: build_analyst_firm_profiles")
    errors = list(state.get("node_errors", []))

    historical = state.get("historical_questions", [])
    competitor = state.get("competitor_questions", [])
    all_questions = historical + competitor

    by_firm: dict[str, list[str]] = defaultdict(list)
    for item in all_questions:
        firm = item.get("analyst_firm", "").strip()
        question = item.get("question", item.get("content", "")).strip()
        if firm and firm not in ("Unknown Firm", "", "N/A") and question:
            by_firm[firm].append(question)

    qualified_firms = {f: qs for f, qs in by_firm.items() if len(qs) >= 2}

    if not qualified_firms:
        logger.info(
            "No analyst firms with 2+ historical questions found. "
            "Synthesis will use 'Multiple Firms' attribution for all questions."
        )
        return {"analyst_firm_profiles": {}, "node_errors": errors}

    try:
        llm = _get_llm()

        lines = []
        for firm, questions in sorted(qualified_firms.items()):
            lines.append(f"\n{firm} ({len(questions)} questions):")
            for q in questions[:10]:
                lines.append(f"  - {q}")
        questions_by_firm_text = "\n".join(lines)

        prompt = ANALYST_FIRM_PROFILE_HUMAN.format(
            company_name=state["company_name"],
            questions_by_firm=questions_by_firm_text,
        )
        response = llm.invoke([
            SystemMessage(content=ANALYST_FIRM_PROFILE_SYSTEM),
            HumanMessage(content=prompt),
        ])
        profiles = _parse_json_response(response.content, "build_analyst_firm_profiles")

        logger.info(
            "Analyst firm profiles built for %d firms: %s",
            len(profiles),
            list(profiles.keys()),
        )
        return {"analyst_firm_profiles": profiles, "node_errors": errors}

    except Exception as exc:
        logger.error("build_analyst_firm_profiles failed: %s", exc)
        errors.append(f"build_analyst_firm_profiles: {exc}")
        return {"analyst_firm_profiles": {}, "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 5: Pattern Analyzer  (v4 enhanced: now includes delta + firm profiles)
# ---------------------------------------------------------------------------
def analyze_patterns(state: AgentState) -> dict:
    """
    Use GPT-4o to identify recurring question patterns and hot topics,
    now enriched with delta signals and analyst firm profiles.
    """
    logger.info("NODE: analyze_patterns")
    errors = list(state.get("node_errors", []))

    try:
        analysis = state.get("press_release_analysis", {})
        delta = state.get("press_release_delta") or {}
        firm_profiles = state.get("analyst_firm_profiles", {})
        historical = state.get("historical_questions", [])
        competitor = state.get("competitor_questions", [])

        def _format_questions(items: list[dict], limit: int = 30) -> str:
            lines = []
            for item in items[:limit]:
                q = item.get("question", item.get("content", ""))
                firm = item.get("analyst_firm", "Unknown Firm")
                co = item.get("company_name", "")
                qtr = item.get("quarter", "")
                yr = item.get("year", "")
                lines.append(f"- [{firm} | {co} {qtr} {yr}] {q}")
            return "\n".join(lines) if lines else "No questions available."

        firm_summary_lines = []
        for firm, profile in list(firm_profiles.items())[:8]:
            topics = ", ".join(profile.get("focus_areas", [])[:3])
            firm_summary_lines.append(f"- {firm}: focuses on {topics}")
        firm_profiles_summary = (
            "\n".join(firm_summary_lines) if firm_summary_lines
            else "No firm profiles available."
        )

        llm = _get_llm()
        prompt = PATTERN_ANALYSIS_HUMAN.format(
            company_name=state["company_name"],
            quarter=state["quarter"],
            year=state["year"],
            key_topics="\n".join(f"- {t}" for t in analysis.get("key_topics", [])),
            delta_summary=delta.get("delta_summary", "No delta analysis available."),
            analyst_probe_areas="\n".join(
                f"- {p}" for p in delta.get("analyst_probe_areas", [])
            ) or "None",
            historical_questions=_format_questions(historical),
            own_count=len(historical),
            competitor_questions=_format_questions(competitor),
            comp_count=len(competitor),
            firm_profiles_summary=firm_profiles_summary,
        )
        response = llm.invoke([
            SystemMessage(content=PATTERN_ANALYSIS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        pattern_data = _parse_json_response(response.content, "analyze_patterns")
        patterns = pattern_data.get("patterns", [])
        hot_topics = pattern_data.get("hot_topics", [])

        logger.info(
            "Pattern analysis complete. Patterns: %d, Hot topics: %d",
            len(patterns), len(hot_topics),
        )
        return {"patterns": patterns, "hot_topics": hot_topics, "node_errors": errors}

    except Exception as exc:
        logger.error("analyze_patterns failed: %s", exc)
        errors.append(f"analyze_patterns: {exc}")
        return {"patterns": [], "hot_topics": [], "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 6: Per-Firm Question Synthesizer  (v4 enhanced)
# ---------------------------------------------------------------------------
def synthesize_predicted_questions(state: AgentState) -> dict:
    """
    Synthesise all gathered intelligence into concrete, per-firm predicted questions.

    v4: questions are attributed to specific analyst firms or "Multiple Firms",
    and delta-triggered questions are flagged explicitly.
    """
    logger.info("NODE: synthesize_predicted_questions")
    errors = list(state.get("node_errors", []))
    settings = get_settings()

    try:
        analysis = state.get("press_release_analysis", {})
        delta = state.get("press_release_delta") or {}
        firm_profiles = state.get("analyst_firm_profiles", {})
        patterns = state.get("patterns", [])
        hot_topics = state.get("hot_topics", [])
        historical = state.get("historical_questions", [])
        competitor = state.get("competitor_questions", [])

        all_questions = historical + competitor
        sample_qs = []
        for item in all_questions[:25]:
            q = item.get("question", "")
            if q and len(q) > 20:
                firm = item.get("analyst_firm", "Unknown")
                sample_qs.append(f"- [{firm}] {q}")
        sample_text = "\n".join(sample_qs) if sample_qs else "No historical sample available."

        firm_profile_lines = []
        for firm, profile in firm_profiles.items():
            topics = ", ".join(profile.get("signature_topics", []))
            style = profile.get("question_style", "")
            count = profile.get("past_question_count", 0)
            firm_profile_lines.append(
                f"- {firm} ({count} historical questions): Topics: {topics}. Style: {style}"
            )
        firm_profiles_text = (
            "\n".join(firm_profile_lines) if firm_profile_lines
            else "No firm profiles available — attribute all questions to 'Multiple Firms'."
        )

        delta_probe_areas = "\n".join(
            f"- {p}" for p in delta.get("analyst_probe_areas", [])
        ) or "No delta analysis available."

        # Format PR→Q learned mappings from Q1-Q3 (Signal 1 — primary signal)
        pr_patterns = state.get("pr_to_question_patterns", [])
        pr_pattern_lines: list[str] = []
        for pattern_entry in pr_patterns:
            qtr = pattern_entry.get("quarter", "?")
            yr = pattern_entry.get("year", "?")
            pr_pattern_lines.append(f"\n=== {qtr} {yr} PR→QUESTION MAPPINGS ===")

            mappings = pattern_entry.get("pr_to_question_mappings", [])
            for m in mappings[:15]:
                firm = m.get("analyst_firm", "Unknown Firm")
                pr_signal = m.get("pr_signal", "")[:200]
                question = m.get("question", "")[:300]
                pattern = m.get("pattern", "")
                pr_pattern_lines.append(
                    f"• Firm: {firm}\n"
                    f"  PR Signal: {pr_signal}\n"
                    f"  Question: {question}\n"
                    f"  Rule: {pattern}"
                )

            triggers = pattern_entry.get("key_pr_triggers", [])
            if triggers:
                pr_pattern_lines.append(f"\nKey PR Triggers ({qtr} {yr}):")
                for t in triggers[:5]:
                    pr_pattern_lines.append(f"  - {t}")

        pr_to_question_patterns_text = (
            "\n".join(pr_pattern_lines)
            if pr_pattern_lines
            else (
                "No historical PR→question mappings available.\n"
                "Use Signals 2 (press release analysis) and 3 (firm profiles) only."
            )
        )

        llm = _get_llm()
        prompt = QUESTION_SYNTHESIS_HUMAN.format(
            company_name=state["company_name"],
            quarter=state["quarter"],
            year=state["year"],
            pr_to_question_patterns=pr_to_question_patterns_text,
            key_topics="\n".join(f"- {t}" for t in analysis.get("key_topics", [])),
            financial_metrics="\n".join(f"- {m}" for m in analysis.get("financial_metrics", [])),
            notable_changes="\n".join(f"- {c}" for c in analysis.get("notable_changes", [])),
            concerns="\n".join(f"- {c}" for c in analysis.get("concerns", [])),
            delta_probe_areas=delta_probe_areas,
            firm_profiles=firm_profiles_text,
            patterns="\n".join(f"- {p}" for p in patterns),
            hot_topics="\n".join(f"- {t}" for t in hot_topics),
            sample_questions=sample_text,
            max_questions=settings.MAX_PREDICTED_QUESTIONS,
        )
        response = llm.invoke([
            SystemMessage(content=QUESTION_SYNTHESIS_SYSTEM),
            HumanMessage(content=prompt),
        ])
        questions = _parse_json_response(response.content, "synthesize_predicted_questions")
        if not isinstance(questions, list):
            questions = questions.get("questions", [])

        for q in questions:
            q.setdefault("predicted_firm", "Multiple Firms")
            q.setdefault("is_delta_triggered", False)
            q.setdefault("refinement_iteration", 0)

        n_firms = len({q.get("predicted_firm", "Multiple Firms") for q in questions})
        n_delta = sum(1 for q in questions if q.get("is_delta_triggered"))
        logger.info(
            "Synthesized %d predicted questions | %d firms represented | %d delta-triggered",
            len(questions), n_firms, n_delta,
        )
        return {"predicted_questions": questions, "node_errors": errors}

    except Exception as exc:
        logger.error("synthesize_predicted_questions failed: %s", exc)
        errors.append(f"synthesize_predicted_questions: {exc}")
        return {"predicted_questions": [], "node_errors": errors, "error": str(exc)}


# ---------------------------------------------------------------------------
# Node 7: Deduplicator and Ranker  (v4 NEW)
# ---------------------------------------------------------------------------
def deduplicate_and_rank(state: AgentState) -> dict:
    """
    Remove semantically duplicate predicted questions and re-rank the final list.

    Deduplication: embeds all predicted questions, builds a cosine similarity matrix,
    and for any pair with similarity > DEDUP_SIMILARITY_THRESHOLD keeps the question
    with higher confidence (ties broken by specific-firm attribution winning over 'Multiple Firms').

    Ranking: delta-triggered questions first, then by confidence (High → Medium → Low),
    then firm-specific before 'Multiple Firms'.
    """
    logger.info("NODE: deduplicate_and_rank")
    errors = list(state.get("node_errors", []))
    questions = list(state.get("predicted_questions", []))

    if len(questions) < 2:
        logger.info("Fewer than 2 questions — skipping deduplication.")
        return {"predicted_questions": questions, "node_errors": errors}

    try:
        embeddings = _get_embeddings()
        texts = [q.get("question", "") for q in questions]
        vecs = embeddings.embed_documents(texts)
        mat = np.array(vecs)

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        mat_norm = mat / norms
        sim_matrix = mat_norm @ mat_norm.T

        # Greedy deduplication: process in order of decreasing quality
        conf_order = sorted(range(len(questions)), key=lambda i: _confidence_rank(questions[i]))
        kept: set[int] = set()
        dropped: set[int] = set()

        for i in conf_order:
            if i in dropped:
                continue
            kept.add(i)
            for j in range(len(questions)):
                if j != i and j not in dropped and j not in kept:
                    if sim_matrix[i, j] >= DEDUP_SIMILARITY_THRESHOLD:
                        logger.debug(
                            "Dropping duplicate (sim=%.3f): '%s'",
                            sim_matrix[i, j], questions[j].get("question", "")[:80],
                        )
                        dropped.add(j)

        deduped = [questions[i] for i in range(len(questions)) if i in kept]

        def _sort_key(q: dict) -> tuple:
            is_delta = 0 if q.get("is_delta_triggered", False) else 1
            conf = _confidence_rank(q)
            is_specific = 0 if q.get("predicted_firm", "Multiple Firms") != "Multiple Firms" else 1
            return (is_delta, conf, is_specific)

        deduped.sort(key=_sort_key)

        logger.info(
            "Deduplication complete: %d → %d questions (removed %d duplicates).",
            len(questions), len(deduped), len(dropped),
        )
        return {"predicted_questions": deduped, "node_errors": errors}

    except Exception as exc:
        logger.error("deduplicate_and_rank failed: %s", exc)
        errors.append(f"deduplicate_and_rank: {exc}")
        return {"predicted_questions": questions, "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 8: Evaluation  (unchanged from v3 — backtesting mode only)
# ---------------------------------------------------------------------------
def evaluate_predictions(state: AgentState) -> dict:
    """
    Compare predicted questions against the ground-truth Q4 analyst questions
    using cosine similarity over Azure OpenAI embeddings.

    This node is a no-op if no ground_truth_questions are in state.
    Only active in backtesting mode (when the actual Q4 transcript is available).
    """
    logger.info("NODE: evaluate_predictions")
    errors = list(state.get("node_errors", []))
    ground_truth = state.get("ground_truth_questions", [])

    if not ground_truth:
        logger.info("No ground-truth questions — skipping evaluation.")
        return {"evaluation_results": None, "node_errors": errors}

    try:
        from evaluation.evaluator import GroundTruthEvaluator

        predicted = state.get("predicted_questions", [])
        ground_truth_qa_pairs = state.get("ground_truth_qa_pairs", [])
        iteration = state.get("refinement_iteration", 0)

        evaluator = GroundTruthEvaluator()

        # Overall evaluation (cosine similarity on plain question strings)
        results = evaluator.evaluate(
            predicted_questions=predicted,
            actual_questions=ground_truth,
        )
        results["iteration"] = iteration

        # Per-firm evaluation — only runs when ground_truth_qa_pairs is populated
        if ground_truth_qa_pairs:
            try:
                per_firm_stats = evaluator.evaluate_per_firm(
                    predicted_questions=predicted,
                    ground_truth_qa_pairs=ground_truth_qa_pairs,
                )
                results["per_firm_stats"] = per_firm_stats
                # Log top-line per-firm summary
                for firm, stats in sorted(per_firm_stats.items()):
                    logger.info(
                        "  [%s] hit_rate=%.1f%% | recall=%d/%d | attr_precision=%.1f%%",
                        firm,
                        stats.get("hit_rate", 0) * 100,
                        stats.get("n_covered", 0),
                        stats.get("n_actual", 0),
                        stats.get("firm_attribution_precision", 0) * 100,
                    )
            except Exception as exc_firm:
                logger.warning("Per-firm evaluation failed: %s", exc_firm)
                results["per_firm_stats"] = {}
        else:
            results["per_firm_stats"] = {}

        history = list(state.get("evaluation_history", []))
        history.append(results)

        logger.info(
            "Eval iteration %d | hit_rate=%.1f%% | avg_sim=%.3f | missed=%d/%d | firms=%d",
            iteration,
            results["hit_rate"] * 100,
            results["avg_max_similarity"],
            results["n_missed"],
            results["n_actual"],
            len(results.get("per_firm_stats", {})),
        )
        return {
            "evaluation_results": results,
            "evaluation_history": history,
            "node_errors": errors,
        }

    except Exception as exc:
        logger.error("evaluate_predictions failed: %s", exc)
        errors.append(f"evaluate_predictions: {exc}")
        return {"evaluation_results": None, "node_errors": errors}


# ---------------------------------------------------------------------------
# Node 9: Refinement  (v4: updated to include new required fields)
# ---------------------------------------------------------------------------
def refine_predictions(state: AgentState) -> dict:
    """
    Use evaluation results to generate additional questions covering missed topics.
    Merges new questions into the existing list and increments refinement iteration.

    v4: refined questions include all required fields (predicted_firm, is_delta_triggered).
    """
    logger.info("NODE: refine_predictions")
    errors = list(state.get("node_errors", []))
    settings = get_settings()

    try:
        eval_results = state.get("evaluation_results") or {}
        missed = eval_results.get("missed_questions", [])
        iteration = state.get("refinement_iteration", 0)
        predicted = list(state.get("predicted_questions", []))
        analysis = state.get("press_release_analysis", {})

        if not missed:
            logger.info("No missed questions — nothing to refine.")
            return {"refinement_iteration": iteration + 1, "node_errors": errors}

        missed_text = "\n".join(
            f"{i+1}. [{item.get('best_similarity', 0):.2f} sim] {item['question']}"
            for i, item in enumerate(missed[:20])
        )
        current_sample = "\n".join(
            f"- [{q.get('predicted_firm','?')}] {q.get('question', '')}"
            for q in predicted[:15]
        )

        max_total = settings.MAX_PREDICTED_QUESTIONS + 10
        n_new = min(len(missed), max_total - len(predicted))
        if n_new <= 0:
            logger.info("Prediction budget full — skipping refinement.")
            return {"refinement_iteration": iteration + 1, "node_errors": errors}

        llm = _get_llm()
        prompt = REFINEMENT_HUMAN.format(
            company_name=state["company_name"],
            quarter=state["quarter"],
            year=state["year"],
            iteration=iteration + 1,
            hit_rate_pct=round(eval_results.get("hit_rate", 0) * 100, 1),
            avg_sim=eval_results.get("avg_max_similarity", 0),
            n_covered=eval_results.get("n_covered", 0),
            n_actual=eval_results.get("n_actual", 0),
            missed_questions=missed_text,
            n_current=len(predicted),
            current_predictions=current_sample,
            key_topics="\n".join(f"- {t}" for t in analysis.get("key_topics", [])),
            n_new=n_new,
        )
        response = llm.invoke([
            SystemMessage(content=REFINEMENT_SYSTEM),
            HumanMessage(content=prompt),
        ])
        new_questions = _parse_json_response(response.content, "refine_predictions")
        if not isinstance(new_questions, list):
            new_questions = new_questions.get("questions", [])

        for q in new_questions:
            q["refinement_iteration"] = iteration + 1
            q.setdefault("predicted_firm", "Multiple Firms")
            q.setdefault("is_delta_triggered", False)

        merged = predicted + new_questions
        logger.info(
            "Refinement iteration %d: added %d questions (total: %d)",
            iteration + 1, len(new_questions), len(merged),
        )
        return {
            "predicted_questions": merged,
            "refinement_iteration": iteration + 1,
            "node_errors": errors,
        }

    except Exception as exc:
        logger.error("refine_predictions failed: %s", exc)
        errors.append(f"refine_predictions: {exc}")
        return {
            "refinement_iteration": state.get("refinement_iteration", 0) + 1,
            "node_errors": errors,
        }
