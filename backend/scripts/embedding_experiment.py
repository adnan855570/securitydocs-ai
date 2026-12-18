"""Learning experiment: embed texts with OpenRouter and rank them by cosine similarity.

THIS SCRIPT CALLS THE REAL (PAID) API. It is for learning/debugging only and is
deliberately not named test_*.py, so pytest never runs it automatically.

Run from the backend/ folder:

  # 1) Three example texts vs. one query (2 small API requests)
  python -m scripts.embedding_experiment

  # 2) A few REAL chunks from a PDF vs. a query (capped at MAX_CHUNKS_ALLOWED)
  python -m scripts.embedding_experiment --pdf ..\\data\\raw\\nist-sp-800-63b-4.pdf --start-page 40 --max-chunks 8
"""

# argparse reads command-line flags; logging shows the client's usage lines.
import argparse
import logging

from app.core.config import settings
from app.embeddings.openrouter import embed_chunks, embed_text, embed_texts
from app.embeddings.similarity import cosine_similarity
from app.ingestion.chunker import chunk_documents
from app.ingestion.pdf_loader import load_pdf

DEFAULT_QUERY = "What guidance is provided about MFA and authentication?"

EXAMPLE_TEXTS = [
    "Multi-factor authentication requires more than one authentication factor.",
    "Incident response preparation helps organizations detect and respond to "
    "cybersecurity incidents.",
    "Zero trust assumes no implicit trust based solely on network location.",
]

# Hard cap so a typo like --max-chunks 3000 can't embed the whole corpus.
MAX_CHUNKS_ALLOWED = 25


def main() -> None:
    """Embed texts + a query, then rank the texts by cosine similarity."""
    parser = argparse.ArgumentParser(description="Local embedding similarity experiment.")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--pdf", help="Use real chunks from this PDF instead of the examples")
    parser.add_argument("--start-page", type=int, default=1, help="First page to take chunks from")
    parser.add_argument("--max-chunks", type=int, default=8)
    args = parser.parse_args()

    # Show the client's usage log lines (tokens, cost), but not httpx's per-request noise.
    logging.basicConfig(level=logging.INFO, format="[usage] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.pdf:
        labels, texts, vectors = _embed_pdf_chunks(args.pdf, args.start_page, args.max_chunks)
    else:
        labels = [f"Example {letter}" for letter in "ABC"]
        texts = EXAMPLE_TEXTS
        vectors = embed_texts(texts)

    # The query MUST be embedded with the same model as the texts, or the
    # vectors live in different "spaces" and similarity scores are meaningless.
    query_vector = embed_text(args.query)

    print(f"\nEmbedding model:     {settings.embedding_model}")
    print(f"Texts embedded:      {len(texts)} (+1 query)")
    print(f"Embedding dimension: {len(query_vector)}")
    print(f"First 5 values of the query vector: {[round(v, 4) for v in query_vector[:5]]}")
    print(f"\nQuery: {args.query!r}\n")

    # Build (score, label, text) tuples; zip walks the three lists side by side.
    scored = [
        (cosine_similarity(query_vector, vector), label, text)
        for label, text, vector in zip(labels, texts, vectors, strict=True)
    ]
    # Highest similarity first: this is what "retrieval" will mean later.
    scored.sort(key=lambda item: item[0], reverse=True)

    print("Ranking (cosine similarity, higher = more similar):")
    # enumerate(start=1) numbers ranks from 1; (score, label, text) unpacks each tuple.
    for rank, (score, label, text) in enumerate(scored, start=1):
        # split() + join() collapses all whitespace/newlines into single spaces.
        preview = " ".join(text.split())[:110]
        print(f"{rank}. {score:.4f}  {label}\n   {preview}...")


def _embed_pdf_chunks(
    pdf_path: str, start_page: int, max_chunks: int
) -> tuple[list[str], list[str], list[list[float]]]:
    """Real pipeline on a SMALL slice: load_pdf -> chunk_documents -> embed."""
    # Enforce the cost cap whatever the user typed.
    max_chunks = min(max_chunks, MAX_CHUNKS_ALLOWED)
    # Keep only pages from start_page onwards.
    pages = [page for page in load_pdf(pdf_path) if page.metadata.page_number >= start_page]
    selected_chunks = chunk_documents(pages)[:max_chunks]
    if not selected_chunks:
        raise SystemExit(f"No chunks found from page {start_page} onwards.")

    embedded = embed_chunks(selected_chunks)
    labels = [
        f"{e.metadata.source} p.{e.metadata.page_number} #{e.metadata.chunk_index}"
        for e in embedded
    ]
    return labels, [e.text for e in embedded], [e.embedding for e in embedded]


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
