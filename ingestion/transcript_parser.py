"""
Parser for real-world earnings call transcripts in the vendor format used by
Refinitiv, S&P Global, Bloomberg, and company IR/SEC filings.

Observed format (Bunge Global Q3 2025 sample):
─────────────────────────────────────────────
  Page 1 – cover + CORPORATE PARTICIPANTS block:
      CORPORATE PARTICIPANTS
      Mark Haden - VP of Investor Relations
      Greg Heckman - Chief Executive Officer
      John Neppl - Chief Financial Officer

  Pages 2-6 – PRESENTATION section (prepared management remarks)

  Pages 6-18 – QUESTION AND ANSWER section:
      Operator
      The next question comes from Pooran Sharma with Stephens Inc. Please go ahead.

      Pooran Sharma
      Good morning... biofuel policy clarity... are you able to give us a sense...?

      Gregory Heckman
      Yes, this was complex enough...

      Pooran Sharma          ← follow-up question (same analyst, same turn block)
      Great. Appreciate that clarity...grain merchandising...?

      Operator
      The next question comes from Salvator Tiano with Bank of America.

  Page 18 – CONCLUSION section

Key characteristics:
  • Speaker name is a SHORT bold heading on its own line (pypdf/DI returns as plain text)
  • Management speakers are named in CORPORATE PARTICIPANTS with their title
  • Analyst firm is in the Operator intro line: "...from NAME with FIRM."
  • Multiple question turns per analyst block (primary + follow-ups)
  • Page footers embedded by pypdf: "CompanyName\nDate" on every page
  • "Operator" is a special fixed speaker name — never an analyst
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

# Keywords that mark a person as management, not an analyst
_MANAGEMENT_TITLE_TOKENS = {
    "chief", "ceo", "cfo", "coo", "cto", "president", "vice", "vp",
    "director", "officer", "investor", "relations", "executive",
    "chairman", "treasurer", "secretary", "manager", "head",
    "controller", "partner", "principal",
}

# Section header patterns — standard vendor format
_QA_HEADER = re.compile(r"question\s+and\s+answer", re.IGNORECASE)
_PRESENTATION_HEADER = re.compile(r"^presentation\s*$", re.IGNORECASE | re.MULTILINE)
_CONCLUSION_HEADER = re.compile(r"^conclusion\s*$", re.IGNORECASE | re.MULTILINE)

# Alternative Q&A headers found in IR / company-published transcripts
_QA_ALT_HEADER = re.compile(
    r"(?:Q\s*[&/]\s*A\b|questions?\s*(?:and|&)\s*answers?)",
    re.IGNORECASE,
)

# First Operator introduction line — strongest signal that Q&A has started
# Works even when there is no explicit section header at all.
# e.g. "The first question comes from John Smith with Goldman Sachs."
_FIRST_QA_OPERATOR = re.compile(
    r"(?:first|next)\s+question\s+(?:comes?\s+from|is\s+from)",
    re.IGNORECASE,
)

# Operator introduction pattern: "…from NAME with FIRM."
# Main pattern: two or more capitalized words
_OPERATOR_INTRO = re.compile(
    r"(?:first|next)\s+question\s+comes?\s+from\s+"
    r"(?P<name>[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)+)"
    r"\s+with\s+"
    r"(?P<firm>[A-Za-z][A-Za-z0-9 &.,'/\-]+?)"
    r"(?:\.\s|$)",
    re.IGNORECASE,
)

# Alternative pattern: more lenient, handles single-word names and various formatting
_OPERATOR_INTRO_LENIENT = re.compile(
    r"(?:first|next)\s+question\s+comes?\s+from\s+"
    r"(?P<name>[A-Z][A-Za-z\s\-\.]+?)"
    r"\s+(?:of\s+|with\s+)?(?:with\s+)?(?:at\s+)?"
    r"(?P<firm>[A-Za-z0-9][A-Za-z0-9 &.,'/\-]+?)"
    r"(?:\.|,|\s*$|\s+Please)",
    re.IGNORECASE,
)

# A "speaker name" line: 1–4 words, each starting with a capital, ≤ 45 chars,
# no sentence-ending punctuation, no numbers.
_SPEAKER_LINE = re.compile(
    r"^(?:[A-Z][a-zA-Z''\-]+\.?\s*){1,5}$"
)

# Page footer patterns to strip (e.g. "Bunge Global\nNovember 5, 2025, 8:00 AM ET")
_PAGE_FOOTER = re.compile(
    r"\n[A-Z][A-Za-z ]+\n"                         # company name line
    r"(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d+,\s+\d{4}[^\n]*\n",
    re.IGNORECASE,
)
# Standalone page numbers at start of a line
_PAGE_NUMBER = re.compile(r"^\d{1,3}\s*$", re.MULTILINE)


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class SpeakerTurn:
    speaker: str
    text: str
    is_management: bool = False
    is_operator: bool = False


@dataclass
class QAPair:
    analyst_name: str
    analyst_firm: str
    question: str
    answer: str
    company_name: str = ""
    quarter: str = ""
    year: int = 0
    call_date: str = ""


# ─── Main parser ──────────────────────────────────────────────────────────────

class VendorTranscriptParser:
    """
    Parses an earnings call transcript string (output of DI OCR or pypdf)
    into structured Q&A pairs.

    Usage:
        parser = VendorTranscriptParser()
        result = parser.parse(text)
        # result.qa_pairs → list[QAPair]
        # result.analyst_questions → list[str]  (just the question text)
    """

    def parse(self, raw_text: str) -> "ParseResult":
        text = self._clean(raw_text)

        management_names = self._extract_management_names(text)
        firm_map = self._extract_firm_map(text)
        qa_text = self._extract_qa_section(text)

        # Even if firm_map is empty, still try to extract turns and build QA pairs
        # (they'll just have "Unknown Firm" for analyst_firm)
        turns = self._split_into_turns(qa_text, management_names)
        qa_pairs = self._build_qa_pairs(turns, firm_map)

        if not qa_pairs:
            logger.warning(
                "Parser extracted 0 Q&A pairs. "
                "firm_map=%s (%d entries) | management_names=%d | turns=%d. "
                "Check that the transcript has 'The next question comes from NAME with FIRM.' "
                "Operator lines so analyst firm attribution works.",
                {k: v for k, v in list(firm_map.items())[:3]} if firm_map else {},
                len(firm_map),
                len(management_names),
                len(turns),
            )
            # Log first few turns for debugging if no QA pairs were extracted
            if turns:
                logger.debug(
                    "Sample turns (first 5): %s",
                    [(t.speaker, t.is_management, t.is_operator, len(t.text)) for t in turns[:5]],
                )
        else:
            logger.info(
                "Parsed %d Q&A pairs | %d management speakers | firm map: %d entries | turns: %d",
                len(qa_pairs),
                len(management_names),
                len(firm_map),
                len(turns),
            )
        return ParseResult(qa_pairs=qa_pairs, management_names=management_names)

    # ── Cleaning ─────────────────────────────────────────────────────────────

    @staticmethod
    def _clean(text: str) -> str:
        """Strip page footers, page numbers, and normalise whitespace."""
        # Remove repeating company footer + date lines
        text = _PAGE_FOOTER.sub("\n", text)
        # Remove standalone page numbers
        text = _PAGE_NUMBER.sub("", text)
        # Collapse 3+ blank lines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    # ── Corporate participants ────────────────────────────────────────────────

    @staticmethod
    def _extract_management_names(text: str) -> set[str]:
        """
        Parse the CORPORATE PARTICIPANTS block to build a set of management
        last-names and full names.

        Expected format:
            CORPORATE PARTICIPANTS
            Mark Haden - VP of Investor Relations
            Greg Heckman - Chief Executive Officer
            ...
        """
        names: set[str] = {"Operator"}  # always management/infra
        block_match = re.search(
            r"CORPORATE PARTICIPANTS\s*\n(.*?)(?:\n\n|\Z)",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if not block_match:
            logger.debug("No CORPORATE PARTICIPANTS block found.")
            return names

        for line in block_match.group(1).splitlines():
            line = line.strip()
            if not line or "-" not in line:
                continue
            name_part, _, title_part = line.partition("-")
            name = name_part.strip()
            # Validate: looks like a real name
            if name and re.match(r"^[A-Z][a-zA-Z. ]+$", name):
                names.add(name)
                # Also add the last name alone for matching "Greg" vs "Gregory"
                parts = name.split()
                if len(parts) >= 2:
                    names.add(parts[-1])  # last name
                    names.add(parts[0])   # first name (e.g. "Greg" for "Greg Heckman")

        logger.debug("Management names: %s", names)
        return names

    # ── Firm map ─────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_firm_map(text: str) -> dict[str, str]:
        """
        Extract analyst-name → firm mapping from Operator introduction lines:
            "The next question comes from Pooran Sharma with Stephens Inc."
        
        Tries two patterns:
        1. Strict: requires full names (e.g. "John Smith with Goldman Sachs")
        2. Lenient (fallback): handles more formatting variations
        """
        firm_map: dict[str, str] = {}
        
        # Try strict pattern first
        for match in _OPERATOR_INTRO.finditer(text):
            name = match.group("name").strip()
            firm = match.group("firm").strip().rstrip(".")
            firm_map[name] = firm
            # Index by last name too for flexible matching later
            last = name.split()[-1]
            if last not in firm_map:
                firm_map[last] = firm
        
        # If no matches with strict pattern, try lenient pattern
        if not firm_map:
            logger.debug("Strict operator intro pattern found no matches. Trying lenient pattern...")
            for match in _OPERATOR_INTRO_LENIENT.finditer(text):
                name = match.group("name").strip()
                firm = match.group("firm").strip().rstrip(".,")
                # Clean up name (remove extra whitespace)
                name = " ".join(name.split())
                firm = " ".join(firm.split())
                if len(name) > 2 and len(firm) > 2:  # sanity check
                    firm_map[name] = firm
                    last = name.split()[-1]
                    if last not in firm_map:
                        firm_map[last] = firm
            
            if firm_map:
                logger.info("Lenient pattern found %d analyst-firm mappings.", len(firm_map))
        return firm_map

    # ── Q&A section isolation ────────────────────────────────────────────────

    @staticmethod
    def _extract_qa_section(text: str) -> str:
        """
        Return the Q&A portion of the transcript using multiple detection
        strategies in order of specificity.

        Many transcripts — especially company-published IR PDFs — do NOT have
        an explicit 'QUESTION AND ANSWER' section header. Instead the format is:
            Operator introduces analyst → analyst asks 2-3 questions → management
            answers → Operator introduces next analyst → repeat.

        Strategies tried in order:
          1. Explicit 'QUESTION AND ANSWER' header (standard Refinitiv/Bloomberg)
          2. Alternative Q&A headers: 'Q&A', 'Questions and Answers', etc.
          3. First Operator introduction line ('The first question comes from…')
             — most reliable for headerless transcripts
          4. Text after the PRESENTATION section ends
          5. Entire text (last resort — turn-splitter will filter management vs analyst)
        """
        def _trim_to_conclusion(text_slice: str, search_from: int) -> str:
            """Cut off at CONCLUSION header if present."""
            end_match = _CONCLUSION_HEADER.search(text_slice, search_from)
            return text_slice[:end_match.start()] if end_match else text_slice

        # ── Strategy 1: explicit 'QUESTION AND ANSWER' header ────────────────
        qa_match = _QA_HEADER.search(text)
        if qa_match:
            logger.debug("Q&A section: found via 'QUESTION AND ANSWER' header.")
            section = text[qa_match.end():]
            return _trim_to_conclusion(section, 0)

        # ── Strategy 2: alternative Q&A headers ──────────────────────────────
        alt_match = _QA_ALT_HEADER.search(text)
        if alt_match:
            logger.debug("Q&A section: found via alternative header (Q&A / Questions and Answers).")
            section = text[alt_match.end():]
            return _trim_to_conclusion(section, 0)

        # ── Strategy 3: first Operator introduction line ──────────────────────
        # "The first/next question comes from NAME with FIRM."
        # Back up to the nearest 'Operator' speaker line before it so we
        # capture the full Operator turn, not just from mid-sentence.
        intro_match = _FIRST_QA_OPERATOR.search(text)
        if intro_match:
            # Look for an 'Operator' speaker line within 300 chars before the intro
            search_start = max(0, intro_match.start() - 300)
            op_line = re.search(
                r"(?:^|\n)(Operator)\s*\n",
                text[search_start:intro_match.start() + 1],
                re.IGNORECASE,
            )
            qa_start = (search_start + op_line.start()) if op_line else intro_match.start()
            logger.debug(
                "Q&A section: found via first Operator introduction line (no explicit header)."
            )
            section = text[qa_start:]
            return _trim_to_conclusion(section, 0)

        # ── Strategy 4: text after the PRESENTATION section ──────────────────
        pres_match = _PRESENTATION_HEADER.search(text)
        if pres_match:
            logger.debug("Q&A section: found via post-PRESENTATION fallback.")
            section = text[pres_match.end():]
            return _trim_to_conclusion(section, 0)

        # ── Strategy 5: entire text ───────────────────────────────────────────
        # No section markers at all — return everything and let the turn-splitter
        # distinguish management speakers from analyst speakers.
        logger.debug(
            "Q&A section: no section markers found — using full transcript text. "
            "Turn-splitter will separate management from analyst speakers."
        )
        return text

    # ── Turn splitting ────────────────────────────────────────────────────────

    def _split_into_turns(
        self, qa_text: str, management_names: set[str]
    ) -> list[SpeakerTurn]:
        """
        Split the Q&A section into a sequence of (speaker, speech) turns.

        A "speaker line" is detected as a short line (≤ 45 chars) that looks
        like a proper name and is followed by body text.  The text until the
        next speaker line is that speaker's turn.
        """
        lines = qa_text.splitlines()
        turns: list[SpeakerTurn] = []
        current_speaker: Optional[str] = None
        current_lines: list[str] = []

        def _flush():
            if current_speaker and current_lines:
                speech = " ".join(l.strip() for l in current_lines if l.strip())
                is_op = current_speaker.lower() == "operator"
                is_mgmt = is_op or self._is_management(current_speaker, management_names)
                turns.append(SpeakerTurn(
                    speaker=current_speaker,
                    text=speech,
                    is_management=is_mgmt,
                    is_operator=is_op,
                ))

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            if self._is_speaker_line(stripped):
                _flush()
                current_speaker = stripped
                current_lines = []
            else:
                current_lines.append(stripped)

        _flush()
        return turns

    @staticmethod
    def _is_speaker_line(line: str) -> bool:
        """
        Heuristic: a speaker name line is short, title-cased, no sentence
        punctuation, and contains 1–4 words.
        """
        if len(line) > 45:
            return False
        # Must not end with sentence-ending punctuation (speech ends with .)
        if line.endswith((".", "?", "!", ":", ",")):
            return False
        # Must look like a proper name: words starting with uppercase
        words = line.split()
        if not (1 <= len(words) <= 5):
            return False
        # Reject all-caps section headers (e.g. "QUESTION AND ANSWER", "CONCLUSION")
        if all(word.isupper() for word in words):
            return False
        for word in words:
            # Allow middle initials like "A."
            clean = word.rstrip(".")
            if not clean or not clean[0].isupper():
                return False
            if any(c.isdigit() for c in word):
                return False
        return True

    @staticmethod
    def _is_management(name: str, management_names: set[str]) -> bool:
        """Check if a speaker is in the management set (by full name or last name)."""
        if name in management_names:
            return True
        # Try last name match
        parts = name.split()
        return bool(parts and parts[-1] in management_names)

    # ── Q&A pair building ─────────────────────────────────────────────────────

    @staticmethod
    def _build_qa_pairs(
        turns: list[SpeakerTurn], firm_map: dict[str, str]
    ) -> list[QAPair]:
        """
        Walk the turn sequence and produce ONE QAPair per analyst per Operator block.

        Real earnings calls follow this pattern:
            Operator → introduces Analyst A
            Analyst A → primary question
            Management → answer
            Analyst A → follow-up question        ← same block, same analyst
            Management → follow-up answer
            Operator → introduces Analyst B
            Analyst B → primary question
            ...

        Treating each analyst speech as a separate QAPair produces context-free
        fragments ("So just to understand what drives that inflection?") that are
        meaningless without the preceding exchange and impossible to predict.

        Instead, we collect ALL of an analyst's questions within one Operator block
        into a single QAPair, with follow-ups appended after the primary question.
        Management responses are concatenated as the combined answer.

        Result: one meaningful, self-contained QAPair per analyst per Operator block.
        """
        pairs: list[QAPair] = []
        i = 0

        while i < len(turns):
            turn = turns[i]

            # Skip Operator and management turns as question sources
            if turn.is_operator or turn.is_management:
                i += 1
                continue

            # ── Start of an analyst block ────────────────────────────────────
            analyst_name = turn.speaker
            firm = (
                firm_map.get(analyst_name)
                or firm_map.get(analyst_name.split()[-1], "Unknown Firm")
            )

            # Collect ALL questions and answers from this analyst until the next
            # Operator turn or until a completely different analyst speaks.
            all_questions: list[str] = []
            all_answers: list[str] = []
            j = i

            while j < len(turns):
                t = turns[j]

                # Operator signals the end of this analyst's block
                if t.is_operator:
                    break

                # A different analyst speaking also ends this block
                if not t.is_management and t.speaker != analyst_name:
                    break

                if t.speaker == analyst_name:
                    q = t.text.strip()
                    # Lower threshold: accept questions >= 10 chars (down from 30)
                    # This allows shorter follow-ups while still filtering trivial acks
                    # If combined_question < 30, might be a follow-up; include it anyway
                    if len(q) >= 10 or not all_questions:  # always include if it's the first utterance
                        all_questions.append(q)
                    elif len(q) < 10:
                        logger.debug("Skipped short utterance (%d chars) from %s: %s", len(q), analyst_name, q[:50])
                elif t.is_management:
                    all_answers.append(t.text)

                j += 1

            if all_questions:
                # Primary question = first utterance; follow-ups are appended
                # with a clear separator so they remain readable.
                if len(all_questions) == 1:
                    combined_question = all_questions[0]
                else:
                    follow_up_parts = " | ".join(all_questions[1:])
                    combined_question = f"{all_questions[0]} | Follow-up: {follow_up_parts}"

                pairs.append(QAPair(
                    analyst_name=analyst_name,
                    analyst_firm=firm,
                    question=combined_question,
                    answer=" ".join(all_answers).strip(),
                ))

            # Advance past the entire analyst block (primary + follow-ups + their answers)
            i = j if j > i else i + 1

        return pairs


# ─── Result wrapper ───────────────────────────────────────────────────────────

@dataclass
class ParseResult:
    qa_pairs: list[QAPair]
    management_names: set[str] = field(default_factory=set)

    @property
    def analyst_questions(self) -> list[str]:
        """Just the question strings — used by GroundTruthEvaluator."""
        return [p.question for p in self.qa_pairs]

    def to_legacy_pairs(
        self,
        company_name: str = "",
        source_type: str = "",
        quarter: str = "",
        year: int = 0,
        call_date: str = "",
    ) -> list[dict]:
        """
        Convert to the legacy dict format expected by DocumentEmbedder.embed_qa_pairs().
        """
        return [
            {
                "analyst_name": p.analyst_name,
                "analyst_firm": p.analyst_firm,
                "question": p.question,
                "answer": p.answer,
                "company_name": company_name,
                "source_type": source_type,
                "quarter": quarter,
                "year": year,
                "call_date": call_date,
            }
            for p in self.qa_pairs
        ]
