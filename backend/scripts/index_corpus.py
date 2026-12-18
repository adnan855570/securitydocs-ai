"""Index the PDF corpus into Pinecone: load -> [clean] -> chunk -> embed -> upsert.

USES REAL, PAID APIs (OpenRouter + Pinecone). Development/ingestion script.

Run from the backend/ folder:

  # Small, safe integration check first (embeds at most 10 chunks):
  python -m scripts.index_corpus --max-chunks 10

  # Full corpus (~3,246 chunks):
  python -m scripts.index_corpus

  # Step 7 cleaned corpus into its OWN namespace (~2,645 chunks):
  python -m scripts.index_corpus --clean --namespace cleaned-v1

  # Step 8 cleaned + structure-aware chunks into their OWN namespace (~2,922 chunks):
  python -m scripts.index_corpus --clean --chunker structured --namespace structured-v1

Safe to rerun: vector IDs are deterministic, so upsert overwrites existing
records instead of duplicating them. It never deletes data or recreates the index.
"""

# argparse: CLI flags; itertools.batched: fixed-size batches; time: polling waits.
import argparse
import itertools
import logging
import time
# Counter counts how often each value appears (used to find duplicate IDs).
from collections import Counter
from pathlib import Path

# Type of a connected Pinecone index handle (used in type hints only).
from pinecone import Index

from app.core.config import settings
from app.embeddings.openrouter import EmbeddingError, embed_chunks
from app.ingestion.chunker import chunk_documents
from app.ingestion.cleaner import clean_documents
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.structured_chunker import chunk_structured
from app.models.document import DocumentChunk
from app.vectorstore.pinecone_store import (
    INDEX_METRIC,
    VectorStoreError,
    ensure_index,
    get_namespace_vector_count,
    get_pinecone_client,
    make_vector_id,
    to_pinecone_record,
    upsert_records,
)

DEFAULT_DATA_DIR = Path("../data/raw")

# Chunks embedded per OpenRouter batch; each batch is then upserted
# (in Pinecone-sized sub-batches) before moving on.
EMBED_BATCH_SIZE = 100

# Pinecone stats are eventually consistent: counts can lag writes a little.
STATS_WAIT_SECONDS = 60

# Frozen experiment namespaces (Steps 6-7). Structured chunks must never be
# written into them, even by a typo in --namespace.
FROZEN_NAMESPACES = ("baseline-v1", "cleaned-v1")


def main() -> None:
    """Load, chunk, embed and upsert the whole corpus, then print a summary."""
    parser = argparse.ArgumentParser(description="Index PDF chunks into Pinecone.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-chunks", type=int, help="Only index the first N chunks (testing)")
    # Step 7 experiment: clean pages before chunking (app/ingestion/cleaner.py).
    parser.add_argument("--clean", action="store_true", help="Apply the conservative cleaner before chunking")
    # None = the configured PINECONE_NAMESPACE (baseline-v1).
    parser.add_argument("--namespace", help="Target namespace, e.g. cleaned-v1")
    # Step 8: choices= makes argparse reject any other value.
    parser.add_argument(
        "--chunker", choices=("recursive", "structured"), default="recursive",
        help="recursive = baseline chunker (default); structured = Step 8 structure-aware chunker",
    )
    args = parser.parse_args()

    namespace = args.namespace or settings.pinecone_namespace
    # Cleaned chunks must never overwrite the control group: their IDs follow
    # the same format, so an upsert into the baseline would silently replace it.
    if args.clean and namespace == settings.pinecone_namespace:
        raise SystemExit(f"--clean must target a separate namespace, not '{namespace}'. Use --namespace cleaned-v1.")
    # The Step 8 experiment = cleaner + structured chunker; both frozen namespaces are off-limits.
    if args.chunker == "structured":
        if not args.clean:
            raise SystemExit("--chunker structured is the Step 8 experiment and requires --clean.")
        if namespace in FROZEN_NAMESPACES or namespace == settings.pinecone_namespace:
            raise SystemExit(f"Refusing to write structured chunks into '{namespace}'. Use --namespace structured-v1.")

    # Keep library logs quiet, except per-batch token usage/cost from OpenRouter.
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("app.embeddings.openrouter").setLevel(logging.INFO)

    chunks, pdf_count, page_count = _load_and_chunk(args.data_dir, clean=args.clean, chunker=args.chunker)
    # --max-chunks keeps only the first N chunks (cheap test runs).
    if args.max_chunks is not None:
        chunks = chunks[: args.max_chunks]
        print(f"--max-chunks: indexing only the first {len(chunks)} chunks")

    _check_ids_are_unique(chunks)

    # Validate/create the index BEFORE spending money on embeddings.
    print(f"\nPreparing Pinecone index '{settings.pinecone_index}'...")
    index = ensure_index(get_pinecone_client())
    count_before = get_namespace_vector_count(index, namespace)
    print(f"Index ready. Namespace '{namespace}' currently holds {count_before} vectors.\n")

    indexed = _embed_and_upsert(index, chunks, namespace)
    count_after = _wait_for_stats(index, namespace, minimum=len(chunks))

    print("\n=== Indexing summary ===")
    print(f"PDFs processed:       {pdf_count}")
    print(f"Pages processed:      {page_count}")
    print(f"Chunks indexed:       {indexed}")
    print(f"Pinecone index:       {settings.pinecone_index} (metric={INDEX_METRIC})")
    print(f"Namespace:            {namespace} (cleaned={args.clean}, chunker={args.chunker})")
    print(f"Vectors in namespace: before={count_before}, after={count_after}")
    print(f"Embedding model:      {settings.embedding_model}")
    print(f"Vector dimension:     {settings.embedding_dimension}")


def _load_and_chunk(
    data_dir: Path, clean: bool = False, chunker: str = "recursive"
) -> tuple[list[DocumentChunk], int, int]:
    """Load (optionally clean) and chunk every PDF; return (chunks, PDF count, page count).

    chunker: "recursive" (baseline chunk_documents) or "structured" (Step 8).
    """
    # glob("*.pdf") finds the PDFs; sorted() makes the order repeatable.
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {data_dir.resolve()}")

    print(f"Found {len(pdf_paths)} PDFs in {data_dir.resolve()}:")
    all_chunks: list[DocumentChunk] = []
    page_count = 0
    for pdf_path in pdf_paths:
        pages = load_pdf(pdf_path)
        # Cleaning sits between the untouched loader and the untouched chunker.
        if clean:
            pages = clean_documents(pages)
        # Same pages, different chunking strategy: the only Step 8 variable.
        chunks = chunk_structured(pages) if chunker == "structured" else chunk_documents(pages)
        print(f"  {pdf_path.name}: {len(pages)} pages -> {len(chunks)} chunks")
        page_count += len(pages)
        all_chunks.extend(chunks)

    print(f"Total: {len(pdf_paths)} PDFs, {page_count} pages, {len(all_chunks)} chunks")
    return all_chunks, len(pdf_paths), page_count


def _check_ids_are_unique(chunks: list[DocumentChunk]) -> None:
    """Stop before uploading if two chunks would get the same vector ID."""
    # Two different chunks with the same ID would silently overwrite each
    # other in Pinecone (e.g. "Report v1.pdf" and "report-v1.pdf" both slug
    # to "report-v1"). Catch it before uploading anything.
    id_counts = Counter(make_vector_id(chunk.metadata) for chunk in chunks)
    duplicates = [vector_id for vector_id, count in id_counts.items() if count > 1]
    if duplicates:
        raise SystemExit(f"Duplicate vector IDs would overwrite each other: {duplicates[:5]}")
    # One run must use ONE ID format, so recursive and structured chunks never mix.
    kinds = {chunk.metadata.chunking for chunk in chunks}
    if len(kinds) > 1:
        raise SystemExit(f"Mixed chunking strategies in one run: {sorted(kinds)}")


def _embed_and_upsert(index: Index, chunks: list[DocumentChunk], namespace: str) -> int:
    """Embed chunks batch by batch and upsert each batch; return count indexed."""
    # list() materializes the batches so len(batches) is known for progress output.
    batches = list(itertools.batched(chunks, EMBED_BATCH_SIZE))
    indexed = 0
    for batch_number, batch in enumerate(batches, start=1):
        label = f"batch {batch_number}/{len(batches)}"
        try:
            print(f"Embedding {label} ({len(batch)} chunks)...")
            # One OpenRouter call for up to 100 chunk texts.
            embedded = embed_chunks(list(batch))

            print(f"Upserting {label}...")
            # Convert each EmbeddedChunk into a flat Pinecone document.
            records = [to_pinecone_record(e, settings.embedding_dimension) for e in embedded]
            indexed += upsert_records(index, records, namespace)
        except (EmbeddingError, VectorStoreError) as exc:
            # Report exactly where it stopped. Rerunning is safe: batches
            # already upserted are simply overwritten with identical data.
            first = batch[0].metadata
            print(
                f"\nFAILED at {label} (starting at {first.source} page {first.page_number}, "
                f"chunk {first.chunk_index}). {indexed} chunks were indexed before the failure.\n"
                f"Reason: {exc}\nRerun the same command to resume safely."
            )
            raise SystemExit(1) from exc
    return indexed


def _wait_for_stats(index: Index, namespace: str, minimum: int) -> int:
    """Poll stats briefly, because counts can lag freshly upserted vectors."""
    # monotonic() is a clock that never jumps backwards; ideal for timeouts.
    deadline = time.monotonic() + STATS_WAIT_SECONDS
    count = get_namespace_vector_count(index, namespace)
    while count < minimum and time.monotonic() < deadline:
        time.sleep(3)
        count = get_namespace_vector_count(index, namespace)
    return count


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
