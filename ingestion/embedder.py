"""
Chunks documents and creates vector embeddings using Azure OpenAI,
then upserts them into Azure AI Search.
"""
import logging
import time
import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import get_settings
from retrieval.azure_search import AzureSearchClient

logger = logging.getLogger(__name__)

# ── Embedding rate-limit knobs ───────────────────────────────────────────────
# How many text chunks to send to the embedding API in a single call.
# Lower = fewer tokens per request = less likely to hit TPM limits.
EMBEDDING_BATCH_SIZE: int = 5

# Seconds to wait between consecutive embedding sub-batches.
EMBEDDING_BATCH_DELAY_S: float = 2.0

# How many times to retry a sub-batch on 429 before giving up.
EMBEDDING_MAX_RETRIES: int = 6

class DocumentEmbedder:
    """
    Orchestrates the full embed-and-index pipeline:
      1. Chunk documents via RecursiveCharacterTextSplitter
      2. Generate embeddings via Azure OpenAI text-embedding-3-large
      3. Upsert vectors into Azure AI Search
    """

    def __init__(self):
        settings = get_settings()
        self._embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            api_key=settings.AZURE_OPENAI_API_KEY,
            azure_deployment=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._search_client = AzureSearchClient()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_and_index_transcripts(
        self, documents: list[Document], batch_size: int = 50
    ) -> int:
        """
        Embed and index a list of transcript Documents.
        Each document is chunked; each chunk becomes one search document.
        Returns total number of chunks indexed.
        """
        all_chunks = self._chunk_documents(documents, doc_type="transcript")
        return self._index_chunks(all_chunks, batch_size=batch_size)

    def embed_and_index_press_release(
        self, document: Document, quarter: str = "", year: int = 0
    ) -> int:
        """
        Embed and index a press release Document.
        Metadata is enriched with quarter/year context.
        Returns total number of chunks indexed.
        """
        document.metadata.setdefault("quarter", quarter)
        document.metadata.setdefault("year", year)
        document.metadata["document_type"] = "press_release"
        chunks = self._chunk_documents([document], doc_type="press_release")
        return self._index_chunks(chunks, batch_size=50)

    def embed_qa_pairs(self, qa_pairs: list[dict[str, Any]], batch_size: int = 50) -> int:
        """
        Embed Q&A pairs extracted from transcripts.
        Each pair is stored as a standalone chunk (question + answer combined).
        Returns total number of pairs indexed.
        """
        search_docs: list[dict[str, Any]] = []
        qa_texts = []
        qa_metadata = []
        
        # Build texts and metadata for batched embedding
        for pair in qa_pairs:
            text = f"Question: {pair['question']}\nAnswer: {pair.get('answer', '')}"
            qa_texts.append(text)
            qa_metadata.append(pair)
        
        # Embed all Q&A pairs with rate limiting
        logger.info(f"Generating embeddings for {len(qa_texts)} Q&A pairs...")
        embeddings = self._batch_embed_with_retries(qa_texts)
        
        # Build search documents
        for text, metadata, embedding in zip(qa_texts, qa_metadata, embeddings):
            search_doc = {
                "id": str(uuid.uuid4()),
                "content": text,
                "question": metadata["question"],
                "answer": metadata.get("answer", ""),
                "analyst_firm": metadata.get("analyst_firm", ""),
                "analyst_name": metadata.get("analyst_name", ""),
                "company_name": metadata.get("company_name", ""),
                "source_type": metadata.get("source_type", ""),
                "quarter": str(metadata.get("quarter", "")),
                "year": str(metadata.get("year", "")),
                "call_date": metadata.get("call_date", ""),
                "chunk_type": "qa_pair",
                "document_type": "transcript",
                "embedding": embedding,
            }
            search_docs.append(search_doc)

        self._search_client.upload_documents(search_docs, batch_size=batch_size)
        logger.info("Indexed %d Q&A pairs into Azure AI Search", len(search_docs))
        return len(search_docs)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _chunk_documents(
        self, documents: list[Document], doc_type: str = "transcript"
    ) -> list[dict[str, Any]]:
        """Split documents into chunks and build search document dicts."""
        chunks: list[dict[str, Any]] = []
        for doc in documents:
            splits = self._splitter.split_documents([doc])
            for split in splits:
                chunk_id = str(uuid.uuid4())
                chunk: dict[str, Any] = {
                    "id": chunk_id,
                    "content": split.page_content,
                    "question": "",
                    "answer": "",
                    "analyst_firm": "",
                    "analyst_name": "",
                    "company_name": split.metadata.get("company_name", ""),
                    "source_type": split.metadata.get("source_type", ""),
                    "quarter": str(split.metadata.get("quarter", "")),
                    "year": str(split.metadata.get("year", "")),
                    "call_date": split.metadata.get("call_date", ""),
                    "chunk_type": "context",
                    "document_type": doc_type,
                    "embedding": [],  # filled below
                }
                chunks.append(chunk)

        # Batch-embed all chunk texts with rate limiting and retries
        texts = [c["content"] for c in chunks]
        logger.info("Generating embeddings for %d chunks (batch_size=%d, delay=%.1fs)...", 
                    len(texts), EMBEDDING_BATCH_SIZE, EMBEDDING_BATCH_DELAY_S)
        embeddings = self._batch_embed_with_retries(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb

        return chunks

    def _batch_embed_with_retries(self, texts: list[str]) -> list[list[float]]:
        """
        Embed texts in small batches with exponential backoff retry logic
        to handle rate limiting (429 errors).
        """
        all_embeddings: list[list[float]] = [[] for _ in texts]
        
        # Process in EMBEDDING_BATCH_SIZE chunks
        for batch_idx in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch_texts = texts[batch_idx : batch_idx + EMBEDDING_BATCH_SIZE]
            batch_end_idx = min(batch_idx + EMBEDDING_BATCH_SIZE, len(texts))
            
            logger.info(f"Embedding batch {batch_idx // EMBEDDING_BATCH_SIZE + 1} "
                       f"({batch_idx}–{batch_end_idx} of {len(texts)})")
            
            # Retry logic with exponential backoff
            for attempt in range(EMBEDDING_MAX_RETRIES):
                try:
                    embeddings = self._embeddings.embed_documents(batch_texts)
                    for local_idx, emb in enumerate(embeddings):
                        all_embeddings[batch_idx + local_idx] = emb
                    
                    # Success: wait before next batch (unless it's the last batch)
                    if batch_idx + EMBEDDING_BATCH_SIZE < len(texts):
                        logger.debug(f"Waiting {EMBEDDING_BATCH_DELAY_S}s before next batch...")
                        time.sleep(EMBEDDING_BATCH_DELAY_S)
                    break
                    
                except Exception as e:
                    if "429" in str(e) or "RateLimitReached" in str(e):
                        if attempt < EMBEDDING_MAX_RETRIES - 1:
                            # Exponential backoff: 2^attempt seconds
                            wait_time = 2 ** attempt
                            logger.warning(
                                f"Rate limit hit. Retry {attempt + 1}/{EMBEDDING_MAX_RETRIES} "
                                f"after {wait_time}s... (batch {batch_idx}–{batch_end_idx})"
                            )
                            time.sleep(wait_time)
                        else:
                            logger.error(f"Rate limit: max retries exceeded for batch {batch_idx}–{batch_end_idx}")
                            raise RuntimeError(
                                f"Failed to embed batch {batch_idx}–{batch_end_idx} after "
                                f"{EMBEDDING_MAX_RETRIES} retries: {e}"
                            ) from e
                    else:
                        # Non-rate-limit error
                        logger.error(f"Embedding failed (non-rate-limit error): {e}")
                        raise
        
        logger.info(f"Successfully embedded all {len(texts)} chunks")
        return all_embeddings

    def _index_chunks(
        self, chunks: list[dict[str, Any]], batch_size: int = 50
    ) -> int:
        """Upsert chunk dicts into Azure AI Search."""
        if not chunks:
            logger.warning("No chunks to index.")
            return 0
        self._search_client.upload_documents(chunks, batch_size=batch_size)
        logger.info("Successfully indexed %d chunks into Azure AI Search", len(chunks))
        return len(chunks)
