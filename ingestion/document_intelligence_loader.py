"""
Azure Document Intelligence PDF extractor.

Used as the primary text extractor for PDFs produced by "Print to PDF"
drivers (Microsoft, macOS, Adobe) where the text is stored as vector glyph
outlines rather than embedded text objects.  pypdf and pdfplumber return
empty strings for these files; only OCR can read them.

Uses the prebuilt-read model which:
  • Performs high-accuracy OCR on each page
  • Returns full document content as a single string in reading order
  • Preserves paragraph structure and line breaks
  • Handles multi-column layouts and complex page footers

Falls back to pypdf if the Document Intelligence endpoint is not configured,
which is fine for digitally-typed PDFs where text IS embedded.
"""
import logging
from pathlib import Path
from typing import Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)


class DocumentIntelligencePDFLoader:
    """
    Wraps the Azure Document Intelligence prebuilt-read model.
    Instantiate once and call extract_text() for each PDF.
    """

    def __init__(self):
        settings = get_settings()
        endpoint = settings.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT
        key = settings.AZURE_DOCUMENT_INTELLIGENCE_KEY

        if not endpoint or not key:
            raise ValueError(
                "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
                "AZURE_DOCUMENT_INTELLIGENCE_KEY must be set in your .env file. "
                "These are required to read 'Print to PDF' documents."
            )

        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError:
            raise ImportError(
                "azure-ai-documentintelligence is required. "
                "Run: pip install azure-ai-documentintelligence"
            )

        self._client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )
        logger.info("DocumentIntelligencePDFLoader ready (endpoint=%s)", endpoint)

    def extract_text(self, file_path: str | Path) -> str:
        """
        OCR a PDF file and return the full document content as plain text.
        Paragraphs are separated by double newlines.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Extracted text string with paragraph structure preserved.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        logger.info("Sending '%s' to Azure Document Intelligence (prebuilt-read)…", path.name)

        with open(path, "rb") as f:
            file_data = f.read()
        
        poller = self._client.begin_analyze_document(
            "prebuilt-read",
            body=file_data,
            content_type="application/octet-stream",
        )

        result = poller.result()
        content: str = result.content or ""

        logger.info(
            "Document Intelligence extracted %d chars from '%s'",
            len(content), path.name,
        )
        return content


# ---------------------------------------------------------------------------
# Module-level convenience function with automatic fallback
# ---------------------------------------------------------------------------

def extract_pdf_text(file_path: str | Path) -> str:
    """
    Extract text from a PDF using the best available method:

    1. Azure Document Intelligence (preferred) — handles ALL PDF types including
       "Print to PDF" / scanned / vector-path documents produced by Microsoft,
       macOS Print, or Adobe. Requires both
       AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and AZURE_DOCUMENT_INTELLIGENCE_KEY
       to be set in .env.
    2. pypdf fallback — works only for digitally-typed PDFs with embedded text
       objects. Returns empty string for "Print to PDF" documents.

    Raises:
        RuntimeError: if neither DI nor pypdf can extract non-empty text.
    """
    path = Path(file_path)
    settings = get_settings()

    di_endpoint = settings.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT
    di_key = settings.AZURE_DOCUMENT_INTELLIGENCE_KEY

    # ── Azure Document Intelligence (primary) ──────────────────────────────
    if di_endpoint and di_key:
        try:
            loader = DocumentIntelligencePDFLoader()
            text = loader.extract_text(path)
            if text.strip():
                logger.info(
                    "Azure Document Intelligence extracted %d chars from '%s'.",
                    len(text), path.name,
                )
                return text
            logger.warning(
                "Document Intelligence returned empty text for '%s'. "
                "Falling back to pypdf.",
                path.name,
            )
        except Exception as exc:
            logger.error(
                "Document Intelligence failed for '%s': %s — falling back to pypdf.",
                path.name, exc,
            )
    else:
        logger.warning(
            "Azure Document Intelligence is not configured "
            "(AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT is empty in .env). "
            "Falling back to pypdf — this will return empty text for "
            "'Print to PDF' documents such as most investor-relations PDFs. "
            "Set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
            "AZURE_DOCUMENT_INTELLIGENCE_KEY in your .env file to enable OCR extraction."
        )

    # ── pypdf fallback ─────────────────────────────────────────────────────
    text = _pypdf_extract(path)
    if not text.strip():
        if not di_endpoint:
            raise RuntimeError(
                f"PDF '{path.name}' returned empty text. "
                "This is likely a 'Print to PDF' or scanned document whose text is "
                "stored as vector paths rather than embedded text objects. "
                "To fix this, set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
                "AZURE_DOCUMENT_INTELLIGENCE_KEY in your .env file and re-run."
            )
        # DI was configured but both methods returned empty — surface the issue
        raise RuntimeError(
            f"PDF '{path.name}' returned empty text from both Azure Document Intelligence "
            "and pypdf. Check that the file is a valid, non-corrupted PDF."
        )
    return text


def _pypdf_extract(path: Path) -> str:
    """Extract text using pypdf (works for embedded-text PDFs only)."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages)
        if not text.strip():
            logger.warning(
                "pypdf returned empty text for '%s'. "
                "The PDF may be a 'Print to PDF' document — "
                "set AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT and "
                "AZURE_DOCUMENT_INTELLIGENCE_KEY to enable OCR extraction.",
                path.name,
            )
        return text
    except ImportError:
        raise ImportError("pypdf is required: pip install pypdf")
