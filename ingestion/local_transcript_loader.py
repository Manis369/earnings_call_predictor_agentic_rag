"""
Loads earnings call transcript documents from local files.

Expected directory structure:
    <TRANSCRIPTS_DIR>/
        own_company/
            <CompanyName>_Q1_2025.pdf   (or .txt / .md / .docx)
            <CompanyName>_Q2_2025.pdf
            <CompanyName>_Q3_2025.pdf
        competitors/
            <CompetitorA>_Q1_2025.pdf
            <CompetitorA>_Q2_2025.pdf
            <CompetitorA>_Q3_2025.pdf
            <CompetitorB>_Q1_2025.pdf
            ...

Filename convention:  <CompanyName>_<Quarter>_<Year>.<ext>
    Example: Acme_Q1_2025.pdf  →  company="Acme", quarter="Q1", year=2025

The loader produces LangChain Documents with the same metadata schema previously
returned by CosmosTranscriptLoader, so the rest of the pipeline (embedder, agents)
requires no changes.
"""
import logging
import re
from pathlib import Path
from typing import Any, Optional

from langchain_core.documents import Document

from config.settings import get_settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".doc"}


class LocalTranscriptLoader:
    """
    Loads earnings call transcript files from a local directory tree and
    converts them to LangChain Documents with structured metadata.
    """

    def __init__(self, transcripts_dir: Optional[str | Path] = None):
        settings = get_settings()
        self._root = Path(transcripts_dir or settings.TRANSCRIPTS_DIR)
        if not self._root.exists():
            raise FileNotFoundError(
                f"Transcripts directory not found: {self._root}\n"
                "Create it with subfolders 'own_company/' and 'competitors/' "
                "and place your transcript files inside."
            )
        logger.info("LocalTranscriptLoader using directory: %s", self._root)

    # ------------------------------------------------------------------
    # Public API  (mirrors CosmosTranscriptLoader)
    # ------------------------------------------------------------------

    def load_all(self) -> list[Document]:
        """Load all transcript files from both own_company and competitors."""
        return self._load_from_subdir("own_company") + self._load_from_subdir("competitors")

    def load_own_company(self, company_name: Optional[str] = None) -> list[Document]:
        """Load transcripts for the primary (own) company."""
        docs = self._load_from_subdir("own_company")
        if company_name:
            docs = [
                d for d in docs
                if d.metadata.get("company_name", "").lower() == company_name.lower()
            ]
        return docs

    def load_competitors(self) -> list[Document]:
        """Load transcripts for all competitor companies."""
        return self._load_from_subdir("competitors")

    def load_by_quarter(
        self,
        quarter: str,
        year: int,
        source_type: Optional[str] = None,
    ) -> list[Document]:
        """Load transcripts matching a specific quarter and year."""
        if source_type == "own_company":
            candidates = self._load_from_subdir("own_company")
        elif source_type == "competitor":
            candidates = self._load_from_subdir("competitors")
        else:
            candidates = self.load_all()

        return [
            d for d in candidates
            if d.metadata.get("quarter", "").upper() == quarter.upper()
            and d.metadata.get("year") == year
        ]

    def load_recent(self, n_quarters: int = 8) -> list[Document]:
        """
        Return the n most recently dated transcripts (sorted by year desc, quarter desc).
        Quarters are ranked Q4 > Q3 > Q2 > Q1.
        """
        quarter_rank = {"Q4": 4, "Q3": 3, "Q2": 2, "Q1": 1}
        docs = self.load_all()
        docs.sort(
            key=lambda d: (
                d.metadata.get("year", 0),
                quarter_rank.get(d.metadata.get("quarter", ""), 0),
            ),
            reverse=True,
        )
        return docs[:n_quarters]

    def extract_qa_pairs(self, doc: Document) -> list[dict[str, Any]]:
        """
        Parse a transcript Document and extract individual Q&A pairs.

        Supports two transcript formats:
        1. Vendor format (Refinitiv / S&P / Bloomberg / IR PDFs) — speaker name
           as a short bold heading, firm identified from Operator lines.
           Handled by VendorTranscriptParser.
        2. Legacy markdown format — **Analyst (Name, Firm):** prefix.
           Handled by the fallback regex path.

        Returns list of dicts with keys:
            analyst_firm, analyst_name, question, answer,
            company_name, source_type, quarter, year, call_date
        """
        from ingestion.transcript_parser import VendorTranscriptParser

        content = doc.page_content
        meta = doc.metadata

        parser = VendorTranscriptParser()
        result = parser.parse(content)

        if result.qa_pairs:
            pairs = result.to_legacy_pairs(
                company_name=meta.get("company_name", ""),
                source_type=meta.get("source_type", ""),
                quarter=meta.get("quarter", ""),
                year=meta.get("year", 0),
                call_date=meta.get("call_date", ""),
            )
            logger.debug(
                "Extracted %d Q&A pairs (vendor format) from '%s'",
                len(pairs), meta.get("filename", "unknown"),
            )
            return pairs

        # Fallback: legacy **Analyst (Name, Firm):** markdown format
        logger.debug(
            "Vendor parser found 0 pairs for '%s', trying legacy markdown format.",
            meta.get("filename", "unknown"),
        )
        return self._extract_qa_pairs_markdown(doc)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_from_subdir(self, subdir: str) -> list[Document]:
        """
        Load all supported transcript files from <root>/<subdir>/.
        subdir should be 'own_company' or 'competitors'.
        """
        source_type = "own_company" if subdir == "own_company" else "competitor"
        folder = self._root / subdir

        if not folder.exists():
            logger.warning("Subfolder not found, skipping: %s", folder)
            return []

        documents: list[Document] = []
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    doc = self._load_file(path, source_type)
                    documents.append(doc)
                    logger.info("Loaded transcript: %s", path.name)
                except Exception as exc:
                    logger.error("Failed to load '%s': %s", path, exc)

        logger.info(
            "Loaded %d transcript(s) from '%s'", len(documents), folder
        )
        return documents

    def _load_file(self, path: Path, source_type: str) -> Document:
        """Read a single transcript file and attach metadata parsed from the filename."""
        content = self._read_content(path)
        company_name, quarter, year = self._parse_filename(path.stem)
        metadata = {
            "id": path.stem,
            "filename": path.name,
            "source": str(path),
            "source_type": source_type,
            "company_name": company_name,
            "quarter": quarter,
            "year": year,
            "fiscal_year": f"FY{year}" if year else "",
            "call_date": "",           # not available from filename; enrich manually if needed
            "analyst_firms": [],
            "document_type": "transcript",
        }
        return Document(page_content=content, metadata=metadata)

    @staticmethod
    def _parse_filename(stem: str) -> tuple[str, str, int]:
        """
        Extract (company_name, quarter, year) from a filename stem.

        Supported patterns:
          Acme_Q1_2025         → ("Acme", "Q1", 2025)
          Acme Corp_Q2_2025    → ("Acme Corp", "Q2", 2025)
          acme-q3-2025         → ("acme", "Q3", 2025)   (dash separator)
          AcmeCorp_2025_Q1     → ("AcmeCorp", "Q1", 2025)

        Falls back gracefully if pattern is not recognised.
        """
        # Normalise separators to underscores
        normalised = re.sub(r"[-\s]+", "_", stem)

        # Match quarter token: Q1 / Q2 / Q3 / Q4
        quarter_match = re.search(r"(Q[1-4])", normalised, re.IGNORECASE)
        # Match 4-digit year
        year_match = re.search(r"(20\d{2})", normalised)

        quarter = quarter_match.group(1).upper() if quarter_match else ""
        year = int(year_match.group(1)) if year_match else 0

        # Company name = everything that is NOT the quarter/year token
        parts = normalised.split("_")
        non_meta = [
            p for p in parts
            if not re.fullmatch(r"Q[1-4]", p, re.IGNORECASE)
            and not re.fullmatch(r"20\d{2}", p)
        ]
        company_name = " ".join(non_meta).strip() if non_meta else stem

        return company_name, quarter, year

    @staticmethod
    def _extract_qa_pairs_markdown(doc: Document) -> list[dict[str, Any]]:
        """
        Legacy fallback for markdown-formatted transcripts:
            **Analyst (Name, Firm):** question text
            **Management:** answer text
        """
        content = doc.page_content
        meta = doc.metadata
        pairs: list[dict[str, Any]] = []

        analyst_pattern = re.compile(
            r"\*\*Analyst\s*\(([^,]+),\s*([^)]+)\)\s*:\*\*\s*(.*?)"
            r"(?=\*\*(?:Analyst|Management|Operator)|$)",
            re.DOTALL | re.IGNORECASE,
        )
        management_pattern = re.compile(
            r"\*\*(?:Management|CEO|CFO|President|Executive)[^:]*:\*\*\s*(.*?)"
            r"(?=\*\*(?:Analyst|Management|CEO|CFO|President|Executive|Operator)|$)",
            re.DOTALL | re.IGNORECASE,
        )

        matches = list(analyst_pattern.finditer(content))
        for i, match in enumerate(matches):
            question_end = match.end()
            next_start = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            segment = content[question_end:next_start]
            answer_match = management_pattern.search(segment)
            pairs.append({
                "analyst_firm": match.group(2).strip(),
                "analyst_name": match.group(1).strip(),
                "question": match.group(3).strip(),
                "answer": answer_match.group(1).strip() if answer_match else "",
                "company_name": meta.get("company_name", ""),
                "source_type": meta.get("source_type", ""),
                "quarter": meta.get("quarter", ""),
                "year": meta.get("year", 0),
                "call_date": meta.get("call_date", ""),
            })
        return pairs

    @staticmethod
    def _read_content(path: Path) -> str:
        """Dispatch to the appropriate extractor based on file extension."""
        suffix = path.suffix.lower()

        if suffix in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="replace")

        if suffix == ".pdf":
            # Uses Azure Document Intelligence when configured (required for
            # "Print to PDF" files), falls back to pypdf for embedded-text PDFs.
            from ingestion.document_intelligence_loader import extract_pdf_text
            return extract_pdf_text(path)

        if suffix in (".docx", ".doc"):
            return LocalTranscriptLoader._read_docx(path)

        # Fallback
        return path.read_text(encoding="utf-8", errors="replace")

    @staticmethod
    def _read_docx(path: Path) -> str:
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(str(path))
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            return "\n\n".join(paragraphs)
        except ImportError:
            raise ImportError(
                "python-docx is required to load DOCX transcripts. Run: pip install python-docx"
            )
