"""
Loads earnings call transcript documents from Azure Cosmos DB.

Cosmos DB schema (EarningsDataL1Clean container):
{
    "id":                "<unique-doc-id>",
    "ticker":            "ADM",                   # company stock ticker
    "year":              "2025",                  # stored as string
    "quarter":           "1" | "2" | "3" | "4",  # stored as string
    "transcript":        "<full markdown text>",  # the earnings call transcript
    "summary":           "<summary text>",
    "guidance":          true | false | "<text>",
    "overall_sentiment": "positive" | "neutral" | "negative",
    "date":              "2025-02-05",
    "timestamp":         "<ISO timestamp>"
}

Quarter values in Cosmos are bare digits ("1", "2", "3", "4").
Within this codebase they are normalised to "Q1" / "Q2" / "Q3" / "Q4"
for consistency with the rest of the pipeline (agents, state, prompts).

Source-type classification:
  own_company  – ticker matches COMPANY_TICKER setting (default: "ADM")
  competitor   – every other ticker
"""
import logging
import re
from typing import Any, Optional

from azure.cosmos import CosmosClient, ContainerProxy, DatabaseProxy
from azure.cosmos.exceptions import CosmosHttpResponseError
from langchain_core.documents import Document

from config.settings import get_settings

logger = logging.getLogger(__name__)


def _normalise_quarter(raw: str) -> str:
    """Convert '1' → 'Q1', 'Q1' → 'Q1', etc."""
    raw = str(raw).strip()
    if re.fullmatch(r"[1-4]", raw):
        return f"Q{raw}"
    if re.fullmatch(r"[Qq][1-4]", raw):
        return raw.upper()
    return raw  # pass through unknown formats


def _cosmos_quarter(q: str) -> str:
    """Convert 'Q1' → '1', '1' → '1' for Cosmos DB queries."""
    q = str(q).strip()
    if re.fullmatch(r"[Qq]([1-4])", q):
        return q[-1]
    return q


class CosmosTranscriptLoader:
    """
    Loads and streams transcript documents from Azure Cosmos DB.

    All public methods return LangChain Documents whose metadata includes:
        id, ticker, company_name, source_type, quarter (Q-prefixed),
        year, date, overall_sentiment.
    """

    def __init__(self):
        settings = get_settings()
        self._own_ticker: str = settings.COMPANY_TICKER.upper()
        self._client = CosmosClient(
            url=settings.COSMOS_DB_URL,
            credential=settings.COSMOS_DB_PRIMARY_KEY,
        )
        self._db: DatabaseProxy = self._client.get_database_client(
            settings.COSMOS_DB_DATABASE_NAME
        )
        self._container: ContainerProxy = self._db.get_container_client(
            settings.COSMOS_DB_CONTAINER_NAME
        )
        logger.info(
            "CosmosTranscriptLoader connected  db='%s'  container='%s'  own_ticker='%s'",
            settings.COSMOS_DB_DATABASE_NAME,
            settings.COSMOS_DB_CONTAINER_NAME,
            self._own_ticker,
        )

    # ------------------------------------------------------------------
    # Public API – loading
    # ------------------------------------------------------------------

    def load_historical(
        self,
        quarters: list[str] | None = None,
        year: str = "2025",
    ) -> list[Document]:
        """
        Load Q1–Q3 transcripts for ALL companies (own + competitors).

        Args:
            quarters: Cosmos quarter strings to include; defaults to ['1','2','3'].
            year:     Year string to filter on; defaults to '2025'.
        """
        quarters = quarters or ["1", "2", "3"]
        cosmos_qs = [_cosmos_quarter(q) for q in quarters]
        q_list = ", ".join(f"'{q}'" for q in cosmos_qs)
        query = (
            f"SELECT * FROM c "
            f"WHERE c.year = '{year}' "
            f"AND c.quarter IN ({q_list})"
        )
        return self._query_to_documents(query)

    def load_own_company(
        self,
        quarters: list[str] | None = None,
        year: str = "2025",
    ) -> list[Document]:
        """Load transcripts for the own company (COMPANY_TICKER)."""
        quarters = quarters or ["1", "2", "3"]
        cosmos_qs = [_cosmos_quarter(q) for q in quarters]
        q_list = ", ".join(f"'{q}'" for q in cosmos_qs)
        query = (
            f"SELECT * FROM c "
            f"WHERE c.ticker = '{self._own_ticker}' "
            f"AND c.year = '{year}' "
            f"AND c.quarter IN ({q_list})"
        )
        return self._query_to_documents(query)

    def load_competitors(
        self,
        quarters: list[str] | None = None,
        year: str = "2025",
    ) -> list[Document]:
        """Load transcripts for all competitor companies (any ticker != own)."""
        quarters = quarters or ["1", "2", "3"]
        cosmos_qs = [_cosmos_quarter(q) for q in quarters]
        q_list = ", ".join(f"'{q}'" for q in cosmos_qs)
        query = (
            f"SELECT * FROM c "
            f"WHERE c.ticker != '{self._own_ticker}' "
            f"AND c.year = '{year}' "
            f"AND c.quarter IN ({q_list})"
        )
        return self._query_to_documents(query)

    def load_by_ticker(self, ticker: str, year: str = "2025") -> list[Document]:
        """Load all available quarters for a specific ticker."""
        query = (
            f"SELECT * FROM c "
            f"WHERE c.ticker = '{ticker.upper()}' "
            f"AND c.year = '{year}'"
        )
        return self._query_to_documents(query)

    def load_transcript_text(
        self,
        ticker: str,
        quarter: str,
        year: str = "2025",
    ) -> str:
        """
        Fetch and return the raw transcript markdown text for a single
        company / quarter / year combination.

        Used by GroundTruthEvaluator to load the Q4 ground-truth transcript.

        Args:
            ticker:  Company ticker, e.g. 'ADM'.
            quarter: Either '4' or 'Q4'.
            year:    Year string, e.g. '2025'.

        Raises:
            ValueError if no matching document is found.
        """
        q = _cosmos_quarter(quarter)
        query = (
            f"SELECT * FROM c "
            f"WHERE c.ticker = '{ticker.upper()}' "
            f"AND c.quarter = '{q}' "
            f"AND c.year = '{year}'"
        )
        try:
            items = list(
                self._container.query_items(
                    query=query, enable_cross_partition_query=True
                )
            )
        except CosmosHttpResponseError as exc:
            logger.error("Cosmos DB query failed: %s", exc)
            raise

        if not items:
            raise ValueError(
                f"No Cosmos document found for ticker='{ticker}' "
                f"quarter='{quarter}' year='{year}'"
            )

        transcript = items[0].get("transcript", "")
        logger.info(
            "Loaded transcript for %s Q%s %s  (%d chars)",
            ticker.upper(), q, year, len(transcript),
        )
        return transcript

    # ------------------------------------------------------------------
    # Public API – Q&A extraction
    # ------------------------------------------------------------------

    def extract_qa_pairs(self, doc: Document) -> list[dict[str, Any]]:
        """
        Extract individual analyst Q&A pairs from a transcript Document.

        The transcripts in Cosmos are stored in markdown format. This method
        uses the markdown analyst-block pattern as the primary extractor, with
        a VendorTranscriptParser fallback for structured call scripts.

        Returns a list of dicts compatible with DocumentEmbedder.embed_qa_pairs().
        """
        content = doc.page_content
        pairs: list[dict[str, Any]] = []

        # ── Primary: markdown format  **Analyst (Name, Firm):** ──────────
        import re as _re
        analyst_pattern = _re.compile(
            r"\*\*Analyst\s*\(([^,]+),\s*([^)]+)\)\s*:\*\*\s*(.*?)"
            r"(?=\*\*(?:Analyst|Management|CEO|CFO|President|Executive|Operator)|$)",
            _re.DOTALL | _re.IGNORECASE,
        )
        management_pattern = _re.compile(
            r"\*\*(?:Management|CEO|CFO|President|Executive)[^:]*:\*\*\s*(.*?)"
            r"(?=\*\*(?:Analyst|Management|CEO|CFO|President|Executive|Operator)|$)",
            _re.DOTALL | _re.IGNORECASE,
        )

        md_matches = list(analyst_pattern.finditer(content))
        if md_matches:
            for i, match in enumerate(md_matches):
                analyst_name = match.group(1).strip()
                analyst_firm = match.group(2).strip()
                question_text = match.group(3).strip()

                answer_text = ""
                q_end = match.end()
                next_start = md_matches[i + 1].start() if i + 1 < len(md_matches) else len(content)
                segment = content[q_end:next_start]
                answer_match = management_pattern.search(segment)
                if answer_match:
                    answer_text = answer_match.group(1).strip()

                pairs.append(
                    {
                        "analyst_firm": analyst_firm,
                        "analyst_name": analyst_name,
                        "question": question_text,
                        "answer": answer_text,
                        "company_name": doc.metadata.get("company_name", ""),
                        "ticker": doc.metadata.get("ticker", ""),
                        "source_type": doc.metadata.get("source_type", ""),
                        "quarter": doc.metadata.get("quarter", ""),
                        "year": doc.metadata.get("year", ""),
                        "call_date": doc.metadata.get("date", ""),
                    }
                )
            logger.debug(
                "Markdown extraction: %d Q&A pairs from %s %s %s",
                len(pairs),
                doc.metadata.get("ticker", "?"),
                doc.metadata.get("quarter", "?"),
                doc.metadata.get("year", "?"),
            )
            return pairs

        # ── Fallback: VendorTranscriptParser (structured call scripts) ────
        try:
            from ingestion.transcript_parser import VendorTranscriptParser
            parser = VendorTranscriptParser()
            result = parser.parse(content)
            if result.qa_pairs:
                pairs = [
                    {
                        "analyst_firm": p.analyst_firm,
                        "analyst_name": p.analyst_name,
                        "question": p.question,
                        "answer": p.answer,
                        "company_name": doc.metadata.get("company_name", ""),
                        "ticker": doc.metadata.get("ticker", ""),
                        "source_type": doc.metadata.get("source_type", ""),
                        "quarter": doc.metadata.get("quarter", ""),
                        "year": doc.metadata.get("year", ""),
                        "call_date": doc.metadata.get("date", ""),
                    }
                    for p in result.qa_pairs
                ]
                logger.debug(
                    "VendorParser extraction: %d Q&A pairs from %s",
                    len(pairs), doc.metadata.get("ticker", "?"),
                )
                return pairs
        except Exception as exc:
            logger.warning("VendorTranscriptParser fallback failed: %s", exc)

        logger.warning(
            "No Q&A pairs extracted from %s %s %s",
            doc.metadata.get("ticker", "?"),
            doc.metadata.get("quarter", "?"),
            doc.metadata.get("year", "?"),
        )
        return []

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _query_to_documents(self, query: str) -> list[Document]:
        """Execute a Cosmos SQL query and return LangChain Documents."""
        documents: list[Document] = []
        try:
            items = list(
                self._container.query_items(
                    query=query, enable_cross_partition_query=True
                )
            )
            for item in items:
                documents.append(self._item_to_document(item))
            logger.info(
                "Cosmos query returned %d document(s)   query=%s",
                len(documents), query[:120],
            )
        except CosmosHttpResponseError as exc:
            logger.error("Cosmos DB query failed: %s", exc)
            raise
        return documents

    def _item_to_document(self, item: dict[str, Any]) -> Document:
        """Convert a Cosmos DB item to a LangChain Document."""
        ticker = item.get("ticker", "").upper()
        quarter_raw = str(item.get("quarter", ""))
        quarter_norm = _normalise_quarter(quarter_raw)
        year = str(item.get("year", ""))

        source_type = (
            "own_company" if ticker == self._own_ticker else "competitor"
        )

        # Use ticker as company_name; enrich with summary when available
        content = item.get("transcript", "")

        metadata = {
            "id": item.get("id", ""),
            "ticker": ticker,
            "company_name": ticker,       # ticker serves as identifier
            "source_type": source_type,
            "quarter": quarter_norm,       # "Q1" / "Q2" / "Q3" / "Q4"
            "year": year,
            "date": item.get("date", ""),
            "overall_sentiment": item.get("overall_sentiment", ""),
            "summary": (item.get("summary") or "")[:500],  # truncated for metadata
        }
        return Document(page_content=content, metadata=metadata)
