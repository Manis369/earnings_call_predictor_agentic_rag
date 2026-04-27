"""
Loads and parses the current quarter press release for the company.
Supports plain text, Markdown, PDF, DOCX formats, and public URLs
(e.g. BusinessWire press release pages).
"""
import logging
import mimetypes
import re
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class PressReleaseLoader:
    """
    Loads a press release from a local file or raw text string.
    Supports .txt, .md, .pdf, and .docx formats.
    """

    def load_from_file(self, file_path: str | Path) -> Document:
        """Load press release from a local file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Press release file not found: {path}")

        suffix = path.suffix.lower()
        logger.info("Loading press release from file: %s (type: %s)", path, suffix)

        if suffix in (".txt", ".md"):
            content = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            content = self._load_pdf(path)
        elif suffix in (".docx", ".doc"):
            content = self._load_docx(path)
        else:
            # Fall back to plain text
            content = path.read_text(encoding="utf-8", errors="replace")

        return Document(
            page_content=content,
            metadata={
                "source": str(path),
                "filename": path.name,
                "file_type": suffix,
                "document_type": "press_release",
            },
        )

    def load_from_url(
        self,
        url: str,
        quarter: Optional[str] = None,
        year: Optional[int] = None,
        timeout: int = 60,
    ) -> Document:
        """
        Fetch a press release from a public web URL and return a Document.

        Handles BOTH formats:
          • Direct PDF URLs  (url ends in .pdf, or server responds with application/pdf)
            → Downloads the PDF bytes, saves to a temp file, and extracts text via
              Azure Document Intelligence (or pypdf fallback).
          • HTML press release pages  (e.g. BusinessWire, GlobeNewswire, IR microsites)
            → Fetches HTML, strips tags, and normalises whitespace.

        Args:
            url:     Public URL — either a direct PDF link or an HTML press release page.
            quarter: Quarter label, e.g. 'Q4'.
            year:    Year, e.g. 2025.
            timeout: HTTP request timeout in seconds (default 60).

        Raises:
            RuntimeError: if the HTTP request fails or the page returns empty content.
        """
        logger.info("Fetching press release from URL: %s", url)
        _BROWSER_HEADERS = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;"
                "q=0.9,application/pdf,*/*;q=0.8"
            ),
        }

        try:
            req = urllib.request.Request(url, headers=_BROWSER_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                content_type = resp.headers.get_content_type() or ""
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"HTTP {exc.code} when fetching press release from {url}: {exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Network error fetching press release from {url}: {exc.reason}"
            ) from exc

        # Detect PDF: by URL suffix or Content-Type header
        is_pdf = (
            url.lower().split("?")[0].endswith(".pdf")
            or "application/pdf" in content_type.lower()
        )

        if is_pdf:
            text = self._extract_pdf_bytes(raw_bytes, source_url=url)
        else:
            encoding = "utf-8"
            text = self._html_to_text(raw_bytes.decode(encoding, errors="replace"))

        if not text.strip():
            raise RuntimeError(
                f"Press release at {url} returned empty content "
                f"(type={'PDF' if is_pdf else 'HTML'})."
            )

        logger.info(
            "Fetched press release from URL | type=%s | chars=%d | quarter=%s | year=%s",
            "PDF" if is_pdf else "HTML", len(text), quarter, year,
        )
        return Document(
            page_content=text,
            metadata={
                "source": url,
                "document_type": "press_release",
                "quarter": quarter or "",
                "year": year or "",
                "url_type": "pdf" if is_pdf else "html",
            },
        )

    def load_from_text(
        self,
        text: str,
        source_name: Optional[str] = None,
        quarter: Optional[str] = None,
        year: Optional[int] = None,
    ) -> Document:
        """Load press release from a raw text string."""
        return Document(
            page_content=text,
            metadata={
                "source": source_name or "raw_text",
                "document_type": "press_release",
                "quarter": quarter or "",
                "year": year or "",
            },
        )

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_pdf(path: Path) -> str:
        """
        Extract text from a local PDF file.
        Uses Azure Document Intelligence when configured (required for
        'Print to PDF' documents), falls back to pypdf for embedded-text PDFs.
        """
        from ingestion.document_intelligence_loader import extract_pdf_text
        return extract_pdf_text(path)

    @staticmethod
    def _extract_pdf_bytes(pdf_bytes: bytes, source_url: str = "") -> str:
        """
        Extract text from raw PDF bytes downloaded from a URL.
        Writes to a temp file then delegates to the same extraction pipeline
        as _load_pdf() (Azure Document Intelligence → pypdf fallback).
        """
        import tempfile
        suffix = ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            from ingestion.document_intelligence_loader import extract_pdf_text
            text = extract_pdf_text(Path(tmp_path))
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        logger.debug(
            "Extracted %d chars from PDF URL bytes (source: %s)",
            len(text), source_url,
        )
        return text

    @staticmethod
    def _load_docx(path: Path) -> str:
        """Extract text from a DOCX using python-docx."""
        try:
            from docx import Document as DocxDocument

            doc = DocxDocument(str(path))
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            return "\n\n".join(paragraphs)
        except ImportError:
            raise ImportError(
                "python-docx is required to load DOCX files. Run: pip install python-docx"
            )

    @staticmethod
    def _html_to_text(html: str) -> str:
        """
        Convert raw HTML to clean plain text.

        Uses BeautifulSoup when available (best quality); falls back to a
        regex-based stripper so the loader works without extra dependencies.
        """
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            # Remove script / style noise
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
        except ImportError:
            # Regex fallback: strip tags, decode common HTML entities
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"&amp;", "&", text)
            text = re.sub(r"&lt;", "<", text)
            text = re.sub(r"&gt;", ">", text)
            text = re.sub(r"&nbsp;", " ", text)
            text = re.sub(r"&#?\w+;", " ", text)

        # Normalise whitespace: collapse runs of blank lines
        lines = [ln.strip() for ln in text.splitlines()]
        cleaned_lines: list[str] = []
        prev_blank = False
        for ln in lines:
            if not ln:
                if not prev_blank:
                    cleaned_lines.append("")
                prev_blank = True
            else:
                cleaned_lines.append(ln)
                prev_blank = False
        return "\n".join(cleaned_lines).strip()
