"""Search the indexed corpus from the command line (baseline dense retrieval).

USES REAL, PAID APIs: one OpenRouter embedding call per query (~$0.000001)
plus one Pinecone search. Nothing is re-indexed and nothing is written.

Run from the backend/ folder:

  python -m scripts.search_corpus "What does NIST recommend for multi-factor authentication?"
  python -m scripts.search_corpus "What is AC-2 Account Management?" --top-k 10
"""

# argparse reads command-line arguments (the query, --top-k) into an object.
import argparse

from app.core.config import settings
from app.embeddings.openrouter import EmbeddingError
from app.retrieval.dense import DEFAULT_TOP_K, RetrievalError, retrieve
from app.vectorstore.pinecone_store import VectorStoreError


def main() -> None:
    """Parse arguments, run one retrieval and print the ranked chunks."""
    parser = argparse.ArgumentParser(description="Search the Pinecone corpus by meaning.")
    # A positional argument: the first plain value on the command line.
    parser.add_argument("query", help="Question to search for (wrap it in quotes)")
    # An optional flag; type=int converts the text "10" into the number 10.
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of results (1-50)")
    args = parser.parse_args()  # "--top-k" becomes args.top_k

    try:
        results = retrieve(args.query, top_k=args.top_k)
    except (ValueError, EmbeddingError, VectorStoreError, RetrievalError) as exc:
        # SystemExit with a message prints it and ends with exit code 1.
        raise SystemExit(f"Search failed: {exc}") from exc

    print(f"Query:\n{args.query}\n")
    print(f"Embedding model:\n{settings.embedding_model}\n")
    print(f"Index:\n{settings.pinecone_index}\n")
    print(f"Namespace:\n{settings.pinecone_namespace}\n")
    print(f"Top {len(results)} results:")

    # enumerate(..., start=1) yields (rank, result) pairs with ranks 1, 2, 3...
    for rank, result in enumerate(results, start=1):
        print(f"\n#{rank}")
        print(f"Score: {result.score:.4f}")  # :.4f = 4 decimal places
        print(f"Source: {result.source}")
        print(f"Page: {result.page_number}")
        print(f"Chunk: {result.chunk_index}")
        print(f"\nText:\n{result.text}")
        print("-" * 60)


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
