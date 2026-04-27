"""
Azure AI Search client wrapper.

Handles:
  - Index creation with vector field (text-embedding-3-large, 3072 dims)
  - Document upsert in batches
  - Hybrid search (keyword + vector)
  - Filtered vector search (by source_type, company_name, etc.)
"""
import logging
from typing import Any, Optional

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    SearchableField,
    VectorSearch,
    VectorSearchProfile,
    ExhaustiveKnnAlgorithmConfiguration,
)
from azure.search.documents.models import VectorizedQuery

from config.settings import get_settings

logger = logging.getLogger(__name__)

# Embedding dimensionality for text-embedding-3-large
EMBEDDING_DIMENSIONS = 3072


class AzureSearchClient:
    """Thin wrapper around Azure AI Search for earnings call RAG."""

    def __init__(self):
        settings = get_settings()
        credential = AzureKeyCredential(settings.AZURE_SEARCH_API_KEY)
        self._index_name = settings.AZURE_SEARCH_INDEX_NAME
        self._index_client = SearchIndexClient(
            endpoint=settings.AZURE_SEARCH_ENDPOINT,
            credential=credential,
        )
        self._search_client = SearchClient(
            endpoint=settings.AZURE_SEARCH_ENDPOINT,
            index_name=self._index_name,
            credential=credential,
        )
        logger.info(
            "AzureSearchClient initialized for index '%s'", self._index_name
        )

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def create_or_update_index(self) -> None:
        """Create (or update) the Azure AI Search index with all required fields."""
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
            SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
            SearchableField(name="question", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
            SearchableField(name="answer", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
            SimpleField(name="analyst_firm", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="analyst_name", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="company_name", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="source_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="quarter", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="year", type=SearchFieldDataType.String, filterable=True, facetable=True),
            SimpleField(name="call_date", type=SearchFieldDataType.String, filterable=True, sortable=True),
            SimpleField(name="chunk_type", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="document_type", type=SearchFieldDataType.String, filterable=True),
            SearchField(
                name="embedding",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=EMBEDDING_DIMENSIONS,
                vector_search_profile_name="hnsw-profile",
            ),
        ]

        vector_search = VectorSearch(
            profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-config")],
            algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        )

        semantic_config = SemanticConfiguration(
            name="earnings-semantic",
            prioritized_fields=SemanticPrioritizedFields(
                content_fields=[SemanticField(field_name="content")],
                keywords_fields=[
                    SemanticField(field_name="question"),
                    SemanticField(field_name="analyst_firm"),
                ],
            ),
        )
        semantic_search = SemanticSearch(configurations=[semantic_config])

        index = SearchIndex(
            name=self._index_name,
            fields=fields,
            vector_search=vector_search,
            semantic_search=semantic_search,
        )

        result = self._index_client.create_or_update_index(index)
        logger.info("Index '%s' created/updated successfully.", result.name)

    def delete_index(self) -> None:
        """Delete the index (use with caution)."""
        self._index_client.delete_index(self._index_name)
        logger.warning("Index '%s' deleted.", self._index_name)

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    def upload_documents(
        self, documents: list[dict[str, Any]], batch_size: int = 50
    ) -> None:
        """Upsert documents into the index in batches."""
        total = len(documents)
        uploaded = 0
        for i in range(0, total, batch_size):
            batch = documents[i : i + batch_size]
            result = self._search_client.upload_documents(documents=batch)
            succeeded = sum(1 for r in result if r.succeeded)
            failed = len(batch) - succeeded
            uploaded += succeeded
            if failed:
                logger.warning(
                    "Batch upload: %d succeeded, %d failed (batch %d/%d)",
                    succeeded, failed, i // batch_size + 1, (total + batch_size - 1) // batch_size,
                )
        logger.info("Uploaded %d/%d documents to Azure AI Search.", uploaded, total)

    # ------------------------------------------------------------------
    # Search operations
    # ------------------------------------------------------------------

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        source_type_filter: Optional[str] = None,
        document_type_filter: Optional[str] = None,
        chunk_type_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Pure vector (kNN) search.
        Optionally filter by source_type (own_company | competitor),
        document_type (transcript | press_release), or chunk_type (qa_pair | context).
        """
        vector_query = VectorizedQuery(
            vector=query_embedding,
            k_nearest_neighbors=top_k,
            fields="embedding",
        )
        filter_parts = []
        if source_type_filter:
            filter_parts.append(f"source_type eq '{source_type_filter}'")
        if document_type_filter:
            filter_parts.append(f"document_type eq '{document_type_filter}'")
        if chunk_type_filter:
            filter_parts.append(f"chunk_type eq '{chunk_type_filter}'")
        filter_expr = " and ".join(filter_parts) if filter_parts else None

        results = self._search_client.search(
            search_text=None,
            vector_queries=[vector_query],
            filter=filter_expr,
            top=top_k,
            select=["id", "content", "question", "answer", "analyst_firm",
                    "analyst_name", "company_name", "source_type", "quarter",
                    "year", "call_date", "chunk_type", "document_type"],
        )
        return [dict(r) for r in results]

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 10,
        source_type_filter: Optional[str] = None,
        document_type_filter: Optional[str] = None,
        chunk_type_filter: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid search: combines BM25 keyword search with vector search.

        Attempts semantic re-ranking first (requires Standard tier); if semantic
        search is unavailable or returns an error (e.g. Free/Basic tier, quota),
        automatically falls back to standard BM25 + vector hybrid search.
        """
        vector_query = VectorizedQuery(
            vector=query_embedding,
            k_nearest_neighbors=top_k,
            fields="embedding",
        )
        filter_parts = []
        if source_type_filter:
            filter_parts.append(f"source_type eq '{source_type_filter}'")
        if document_type_filter:
            filter_parts.append(f"document_type eq '{document_type_filter}'")
        if chunk_type_filter:
            filter_parts.append(f"chunk_type eq '{chunk_type_filter}'")
        filter_expr = " and ".join(filter_parts) if filter_parts else None

        _select = [
            "id", "content", "question", "answer", "analyst_firm",
            "analyst_name", "company_name", "source_type", "quarter",
            "year", "call_date", "chunk_type", "document_type",
        ]

        # ── Attempt 1: semantic hybrid search (Standard tier) ──────────────
        try:
            results = self._search_client.search(
                search_text=query_text,
                vector_queries=[vector_query],
                filter=filter_expr,
                top=top_k,
                query_type="semantic",
                semantic_configuration_name="earnings-semantic",
                select=_select,
            )
            docs = [dict(r) for r in results]
            logger.debug(
                "Semantic hybrid search returned %d results (filter=%s).",
                len(docs), filter_expr,
            )
            return docs
        except Exception as exc:
            logger.warning(
                "Semantic hybrid search failed (%s). "
                "Falling back to standard hybrid search (no semantic ranker). "
                "Upgrade to Azure AI Search Standard tier for semantic ranking.",
                exc,
            )

        # ── Attempt 2: standard hybrid search (BM25 + vector, no semantic) ─
        try:
            results = self._search_client.search(
                search_text=query_text,
                vector_queries=[vector_query],
                filter=filter_expr,
                top=top_k,
                select=_select,
            )
            docs = [dict(r) for r in results]
            logger.debug(
                "Standard hybrid search returned %d results (filter=%s).",
                len(docs), filter_expr,
            )
            return docs
        except Exception as exc:
            logger.error("Standard hybrid search failed: %s", exc)
            raise

    def search_qa_pairs(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 10,
        source_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid search restricted to Q&A pair chunks (chunk_type='qa_pair').

        If no results are returned with the qa_pair filter (e.g. transcripts were
        indexed without Q&A extraction), automatically widens the search to all
        transcript chunks so the pipeline can still surface relevant content.
        """
        results = self.hybrid_search(
            query_text=query_text,
            query_embedding=query_embedding,
            top_k=top_k,
            source_type_filter=source_type,
            document_type_filter="transcript",
            chunk_type_filter="qa_pair",
        )

        if results:
            return results

        # Fallback: search all transcript chunks (context chunks included)
        logger.warning(
            "No qa_pair chunks found for source_type=%s – falling back to all "
            "transcript chunks. Re-index with Q&A extraction enabled for best results.",
            source_type,
        )
        return self.hybrid_search(
            query_text=query_text,
            query_embedding=query_embedding,
            top_k=top_k,
            source_type_filter=source_type,
            document_type_filter="transcript",
            chunk_type_filter=None,  # no chunk_type restriction
        )
