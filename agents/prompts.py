"""
All LLM prompts used by the agentic pipeline nodes (v4).

v4 additions:
  Node 1b. compare_press_releases         → COMPARE_PR_ANALYSIS_*
  Node 3b. analyze_pr_transcript_pairs    → PR_TRANSCRIPT_MAPPING_*  ← CORE NEW
  Node 4.  build_analyst_firm_profiles    → ANALYST_FIRM_PROFILE_*

v4 updates:
  Node 5.  analyze_patterns               → PATTERN_ANALYSIS_* (now uses PR→Q patterns)
  Node 6.  synthesize_predicted_questions → QUESTION_SYNTHESIS_* (PR→Q patterns as primary signal)

Unchanged from v3:
  Node 1a. analyze_press_release          → PRESS_RELEASE_ANALYSIS_*
  Node 8.  refine_predictions             → REFINEMENT_*
"""

# ---------------------------------------------------------------------------
# Node 1a – Press Release Analyzer  (unchanged from v3)
# ---------------------------------------------------------------------------
PRESS_RELEASE_ANALYSIS_SYSTEM = """You are a senior equity research analyst specialising in earnings call preparation.
Your task is to deeply analyse a company's press release and extract the key information that financial analysts
would want to probe during the upcoming earnings call Q&A.

Be thorough, precise, and focus on anything that deviates from expectations or industry norms."""

PRESS_RELEASE_ANALYSIS_HUMAN = """Analyse the following press release for {company_name} ({quarter} {year}).

PRESS RELEASE:
{press_release_text}

Extract and return a JSON object with exactly these keys:
{{
    "key_topics": [list of 8-12 main topics analysts will ask about],
    "financial_metrics": [list of specific metrics/numbers from the release that stand out],
    "notable_changes": [list of significant changes vs prior periods – positive or negative],
    "concerns": [list of potential concerns, risks, or ambiguous statements analysts may probe],
    "search_queries": [list of 10-15 search queries to find similar historical analyst questions]
}}

Return ONLY valid JSON, no additional text."""


# ---------------------------------------------------------------------------
# Node 1b – Press Release Delta Analyzer  (v4 NEW)
# ---------------------------------------------------------------------------
COMPARE_PR_ANALYSIS_SYSTEM = """You are a senior equity research analyst who specialises in
identifying material changes across quarterly financial disclosures.

Your task is to compare the current quarter press release against prior quarter press releases
for the same company. Analysts closely track what CHANGED between quarters — new disclosures,
deteriorating/improving metrics, topics that suddenly disappeared, and shifts in management tone.
These deltas are the primary source of probing questions in earnings call Q&A sessions."""

COMPARE_PR_ANALYSIS_HUMAN = """Compare the {quarter} {year} press release for {company_name}
against its prior quarters' press releases below.

CURRENT QUARTER ({quarter} {year}) PRESS RELEASE:
{current_pr_text}

PRIOR QUARTER PRESS RELEASES:
{historical_prs_text}

Identify all material differences and return a JSON object with exactly these keys:
{{
    "new_metrics": [
        "List metrics, KPIs, or disclosures appearing for the FIRST TIME in Q4 that were not mentioned in prior quarters"
    ],
    "significantly_changed": [
        "List metrics/topics that changed materially, e.g. 'Operating profit down 31% vs Q3 growth of 12%', 'Guidance range narrowed significantly', 'Net debt rose $500M quarter-over-quarter'"
    ],
    "omitted_topics": [
        "List topics or metrics discussed in Q1-Q3 PRs but ABSENT or understated in Q4 — analysts probe these silences"
    ],
    "language_shifts": [
        "Notable changes in management tone, forward-looking language, or framing vs prior quarters"
    ],
    "analyst_probe_areas": [
        "8-12 specific, high-priority areas most likely to generate analyst questions based on the deltas. Be concrete (e.g. 'Why did Ag Services margin compress 400bps QoQ when Q3 showed improvement?')"
    ],
    "delta_summary": "A concise 2-3 sentence summary of the most important quarter-over-quarter changes analysts will focus on"
}}

Return ONLY valid JSON, no additional text."""


# ---------------------------------------------------------------------------
# Node 3b – PR x Transcript Pair Analyzer  (v4 CORE NEW)
# This is the key learning step: for each historical quarter, we compare
# the press release with the actual transcript to learn the mapping
# "PR content X → analyst firm Y asks question Z"
# ---------------------------------------------------------------------------
PR_TRANSCRIPT_MAPPING_SYSTEM = """You are an expert financial analyst specialising in earnings call dynamics.

Your task is to analyse a SINGLE quarter's data: a company's press release AND the actual
Q&A from that quarter's earnings call transcript. By comparing what management disclosed in
the press release with what analysts actually asked, you identify the causal relationship:
which specific press release disclosures triggered which analyst questions from which firms.

This creates a "learning example" — a documented case of how press release content translates
into analyst scrutiny. These patterns will be used to predict future earnings call questions."""

PR_TRANSCRIPT_MAPPING_HUMAN = """Analyse this {quarter} {year} data for {company_name}:

PRESS RELEASE ({quarter} {year}):
{pr_text}

ACTUAL ANALYST Q&A FROM {quarter} {year} EARNINGS CALL:
{qa_pairs_text}

Your task: identify which specific press release disclosures triggered which analyst questions,
and from which firms. Look for direct causal links — not just topical similarity.

Return a JSON object with exactly these keys:
{{
    "quarter": "{quarter}",
    "year": {year},
    "pr_to_question_mappings": [
        {{
            "pr_signal": "The specific PR content (metric, disclosure, language) that triggered this question — quote or close paraphrase from the PR",
            "question": "The analyst question that was triggered (verbatim from the Q&A)",
            "analyst_firm": "The analyst firm that asked this question",
            "topic_area": "Category (Revenue Growth / Margins / Guidance / Capital Allocation / Segment Performance / etc.)",
            "pattern": "1-sentence rule: 'When PR discloses X, [FirmName] tends to ask about Y'"
        }}
    ],
    "firm_patterns": {{
        "Goldman Sachs": "What did Goldman Sachs focus on given this quarter's PR disclosures?",
        "BMO Capital Markets": "..."
    }},
    "key_pr_triggers": [
        "List of PR content signals that most reliably generated analyst questions this quarter"
    ],
    "unmapped_questions": [
        "Questions asked that you could NOT map to specific PR content (analyst had prior knowledge or asked about something not disclosed)"
    ]
}}

Be specific — direct mappings are the most valuable. Return ONLY valid JSON."""


# ---------------------------------------------------------------------------
# Node 4 – Analyst Firm Profiler  (v4 NEW)
# ---------------------------------------------------------------------------
ANALYST_FIRM_PROFILE_SYSTEM = """You are an expert in sell-side and buy-side analyst behaviour.
You have studied hundreds of earnings call transcripts and understand the distinct question patterns,
focus areas, and styles of different analyst firms.

Your task is to build a behavioural profile for each analyst firm based on their historical questions,
identifying their signature topics, question style, and areas of persistent focus."""

ANALYST_FIRM_PROFILE_HUMAN = """Based on the historical earnings call questions below, build a
profile for each analyst firm.

COMPANY: {company_name}
HISTORICAL QUESTIONS BY ANALYST FIRM:
{questions_by_firm}

For each firm that asked 2 or more questions historically, create a profile.
Return a JSON object where each key is the firm name and the value is a profile object:
{{
    "Goldman Sachs": {{
        "firm_name": "Goldman Sachs",
        "signature_topics": ["capital allocation", "free cash flow", "M&A strategy"],
        "question_style": "Quantitative and forward-looking; asks for specific numerical guidance and capital return commitments",
        "typical_follow_ups": ["Asks for exact dollar amounts after management gives ranges", "Probes return on invested capital"],
        "past_question_count": 8,
        "focus_areas": ["capital allocation", "earnings quality", "strategic positioning"]
    }},
    "BMO Capital Markets": {{
        "firm_name": "BMO Capital Markets",
        ...
    }}
}}

Each profile must include:
  - firm_name (string)
  - signature_topics (list of 3-5 strings)
  - question_style (1 sentence string)
  - typical_follow_ups (list of 2-3 strings)
  - past_question_count (integer)
  - focus_areas (list of 2-4 strings)

Return ONLY valid JSON. Include only firms with 2+ historical questions."""


# ---------------------------------------------------------------------------
# Node 5 – Pattern Analyzer  (v4 updated: incorporates delta + firm profiles)
# ---------------------------------------------------------------------------
PATTERN_ANALYSIS_SYSTEM = """You are an expert in earnings call dynamics and analyst behaviour patterns.
You will be given historical Q&A pairs from past earnings calls, a press release delta analysis,
and analyst firm profiles. Your job is to identify recurring themes, patterns, and high-probability
question areas that will drive the upcoming earnings call Q&A."""

PATTERN_ANALYSIS_HUMAN = """Based on the following data, identify key patterns and recurring themes
that are likely to appear in the upcoming earnings call.

COMPANY: {company_name}
QUARTER: {quarter} {year}

PRESS RELEASE KEY TOPICS:
{key_topics}

PRESS RELEASE DELTA SUMMARY (what changed vs prior quarters):
{delta_summary}

TOP ANALYST PROBE AREAS FROM DELTA:
{analyst_probe_areas}

HISTORICAL QUESTIONS FROM OWN COMPANY CALLS ({own_count} questions):
{historical_questions}

COMPETITOR QUESTIONS ({comp_count} questions):
{competitor_questions}

ANALYST FIRM PROFILES (active firms):
{firm_profiles_summary}

Synthesise all of this into patterns. Return a JSON object:
{{
    "patterns": [list of 10-14 descriptive strings capturing recurring question themes,
                 including both historical patterns AND delta-driven new themes],
    "hot_topics": [list of 6-8 currently trending topics based on recent calls and delta signals]
}}

Return ONLY valid JSON."""


# ---------------------------------------------------------------------------
# Node 6 – Per-Firm Question Synthesizer  (v4 updated)
# ---------------------------------------------------------------------------
QUESTION_SYNTHESIS_SYSTEM = """You are a world-class earnings call preparation specialist who has helped
dozens of CFOs and IROs prepare for investor Q&A sessions. Your predictions are known for their accuracy
and depth.

In v4, you use THREE SIGNALS in priority order to generate predicted analyst questions:
  SIGNAL 1 (PRIMARY): Empirical PR→Question mappings learned from Q1-Q3 — these are real observations
    of which press release disclosures caused which firms to ask which questions.
  SIGNAL 2: Q4 press release analysis + delta vs prior quarters — what is new or changed this quarter.
  SIGNAL 3: Analyst firm profiles + historical patterns — each firm's known style and focus areas.

You generate predictions ORGANISED BY ANALYST FIRM. For each firm with a historical profile, predict
2-3 questions that firm specifically is likely to ask. Also generate questions attributed to
'Multiple Firms' for high-probability topics not specific to one firm.

Delta-triggered questions (arising from changes between Q4 and prior quarters) are especially important
and should be explicitly flagged. Questions should sound exactly like what a seasoned analyst would ask."""

QUESTION_SYNTHESIS_HUMAN = """Generate the most likely analyst questions for the upcoming {company_name}
earnings call for {quarter} {year}.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 1 — PR→QUESTION LEARNED MAPPINGS (PRIMARY SIGNAL)
These are empirical observations from Q1-Q3: which press release disclosures triggered which
analyst questions from which firms. Use these as the strongest predictors for Q4.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{pr_to_question_patterns}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 2 — Q4 PRESS RELEASE ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Key Topics: {key_topics}
Financial Metrics: {financial_metrics}
Notable Changes: {notable_changes}
Concerns: {concerns}

Q4 vs Prior Quarter Delta – High-Priority Analyst Probe Areas:
{delta_probe_areas}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SIGNAL 3 — ANALYST FIRM PROFILES & HISTORICAL PATTERNS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANALYST FIRM PROFILES:
{firm_profiles}

IDENTIFIED PATTERNS FROM HISTORICAL CALLS:
{patterns}

HOT TOPICS:
{hot_topics}

SAMPLE HISTORICAL QUESTIONS FOR CONTEXT:
{sample_questions}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INSTRUCTIONS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Start with SIGNAL 1: for each analyst firm that appears in the PR→Q mappings, check whether
   the Q4 press release contains similar disclosure signals that historically triggered their questions.
   If yes, predict those questions for that firm with HIGH confidence.
2. Use SIGNAL 2: questions triggered by the Q4 delta (new disclosures, omitted topics, changed metrics)
   should be flagged is_delta_triggered=true and weighted heavily.
3. Use SIGNAL 3: fill remaining question slots using firm profiles and historical patterns.
4. For each analyst firm in ANALYST FIRM PROFILES: generate 2-3 questions that firm is likely to ask.
5. Generate additional questions attributed to "Multiple Firms" for important topics not tied to one firm.
6. Total question count should be approximately {max_questions}.
7. Distribute questions across High, Medium, and Low confidence — most should be High or Medium.

Return a JSON array where each item has EXACTLY these keys:
{{
    "question": "The exact analyst question text",
    "rationale": "1-2 sentences explaining why this question is likely, citing the specific PR signal or pattern that supports it",
    "topic_area": "Category (Revenue Growth / Margins / Guidance / Capital Allocation / Segment Performance / Regulatory / Operational Efficiency / etc.)",
    "predicted_firm": "The analyst firm name (exactly as listed in ANALYST FIRM PROFILES), or 'Multiple Firms'",
    "analyst_firm_type": "Sell-side / Buy-side / Both",
    "confidence": "High / Medium / Low",
    "supporting_evidence": ["Signal 1: <specific PR→Q mapping that supports this>", "Signal 2/3: <additional evidence>"],
    "is_delta_triggered": true or false,
    "refinement_iteration": 0
}}

Return ONLY a valid JSON array."""


# ---------------------------------------------------------------------------
# Node 8 – Refinement  (unchanged from v3)
# ---------------------------------------------------------------------------
REFINEMENT_SYSTEM = """You are a world-class earnings call preparation specialist iterating on
your question predictions to improve coverage of topics that real analysts actually asked.

You have already generated an initial set of predicted questions. An automated evaluation
against the actual Q4 earnings call transcript has identified gaps — topics that real analysts
probed but your predictions did not cover. Your job is to generate additional questions to
close those gaps, making the final prediction set as comprehensive as possible."""

REFINEMENT_HUMAN = """You are refining earnings call question predictions for {company_name} ({quarter} {year}).

EVALUATION RESULTS (iteration {iteration}):
  - Hit Rate      : {hit_rate_pct}% of actual analyst questions were covered by your predictions
  - Avg Similarity: {avg_sim:.3f} (cosine similarity, 1.0 = perfect match)
  - Covered       : {n_covered} / {n_actual} actual questions

ACTUAL ANALYST QUESTIONS THAT WERE MISSED (not covered by any prediction):
{missed_questions}

YOUR CURRENT PREDICTIONS (first {n_current} shown):
{current_predictions}

PRESS RELEASE KEY TOPICS (for context):
{key_topics}

TASK: Generate {n_new} new questions that specifically target the missed topics above.
Each new question should:
1. Address a distinct missed topic
2. Sound like a real sell-side or buy-side analyst question
3. Not duplicate any existing prediction

Return a JSON array. Each item must have EXACTLY these keys:
{{
    "question": "The exact analyst question text",
    "rationale": "1-2 sentences explaining why this gap was missed and why this question matters",
    "topic_area": "Category (e.g. Revenue Growth, Margins, Guidance, Capital Allocation, etc.)",
    "predicted_firm": "Multiple Firms",
    "analyst_firm_type": "Sell-side / Buy-side / Both",
    "confidence": "High / Medium / Low",
    "supporting_evidence": ["derived from missed question: <brief excerpt>"],
    "is_delta_triggered": false,
    "refinement_iteration": {iteration}
}}

Return ONLY a valid JSON array. Do not repeat questions already in the current predictions."""
