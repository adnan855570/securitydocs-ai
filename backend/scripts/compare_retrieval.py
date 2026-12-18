"""Compare dense, lexical (BM25) and hybrid (RRF) rankings for one query (Step 9).

USES REAL, PAID APIs unless --lexical-only: ONE OpenRouter embedding + one
Pinecone search (namespace structured-v1). The hybrid ranking is fused from
those same two candidate lists, so the query is embedded only once.

Run from the backend/ folder:

  python -m scripts.compare_retrieval --query "What does control enhancement IA-2(1) require?"
  python -m scripts.compare_retrieval --query "What is AC-2 Account Management?" --show 5
  # Where did one particular chunk land in each ranking?
  python -m scripts.compare_retrieval --query "What does control enhancement IA-2(1) require?" \
      --track nist-sp-800-53-r5-p159-s3
  # Offline: BM25 only, no API calls.
  python -m scripts.compare_retrieval --query "What is GV.SC?" --lexical-only
  # Step 10: also rerank the hybrid candidates (paid: + ONE Pinecone rerank call).
  python -m scripts.compare_retrieval --query "What is AC-2 Account Management?" --rerank
"""

import argparse
# perf_counter: a high-resolution clock, used for simple latency measurements.
from time import perf_counter

from app.embeddings.openrouter import EmbeddingError
from app.models.document import RetrievalResult
from app.retrieval import dense, lexical
from app.retrieval.dense import RetrievalError
from app.retrieval.hybrid import DEFAULT_CANDIDATE_DEPTH, fuse_results
from app.retrieval.lexical import STRUCTURED_NAMESPACE
from app.retrieval.reranked import get_default_reranker
from app.retrieval.reranker import RerankError, rerank_results
from app.vectorstore.pinecone_store import VectorStoreError

# Results printed per section by default (the evaluation depth).
DEFAULT_SHOW = 10

# Characters of chunk text shown per result (after the prefix line).
PREVIEW_CHARS = 120


def main() -> None:
    """Retrieve candidates once, fuse them, print the three rankings side by side."""
    parser = argparse.ArgumentParser(description="Compare dense, lexical and hybrid retrieval.")
    parser.add_argument("--query", required=True, help="Question to search for (wrap it in quotes)")
    parser.add_argument("--show", type=int, default=DEFAULT_SHOW, help="Results printed per ranking")
    parser.add_argument("--depth", type=int, default=DEFAULT_CANDIDATE_DEPTH, help="Candidates per retriever")
    # action="append": the flag may be repeated; values are collected in a list.
    parser.add_argument("--track", action="append", default=[], help="Vector ID whose ranks to report")
    parser.add_argument("--lexical-only", action="store_true", help="BM25 only (offline, no API calls)")
    parser.add_argument("--rerank", action="store_true", help="Also rerank the hybrid candidates (paid)")
    args = parser.parse_args()
    if args.rerank and args.lexical_only:
        raise SystemExit("--rerank needs the dense side too; drop --lexical-only")

    reranked_results: list[RetrievalResult] = []
    try:
        started = perf_counter()
        lexical_results = lexical.retrieve(args.query, top_k=args.depth)
        dense_results = [] if args.lexical_only else dense.retrieve(
            args.query, top_k=args.depth, namespace=STRUCTURED_NAMESPACE
        )
        # Fuse the SAME candidates shown above: no second embedding call.
        hybrid_results = fuse_results(dense_results, lexical_results, top_k=args.depth)
        retrieved = perf_counter()
        if args.rerank:
            # Rerank ALL hybrid candidates (top_k = their count) so every one gets a final rank.
            reranked_results = rerank_results(
                args.query, hybrid_results, get_default_reranker(), top_k=len(hybrid_results)
            )
        finished = perf_counter()
    except (ValueError, EmbeddingError, VectorStoreError, RetrievalError, RerankError, FileNotFoundError) as exc:
        raise SystemExit(f"Comparison failed: {exc}") from exc

    print(f"Query: {args.query}")
    print(f"Corpus: {STRUCTURED_NAMESPACE} | candidates per retriever: {args.depth}")
    if not args.lexical_only:
        print_section("DENSE RESULTS (cosine similarity)", dense_results, args.show)
    print_section("LEXICAL RESULTS (BM25)", lexical_results, args.show)
    if not args.lexical_only:
        print_section("HYBRID RESULTS (RRF of dense + lexical)", hybrid_results, args.show)
    if args.rerank:
        print_section(f"RERANKED RESULTS ({get_default_reranker().name} over the "
                      f"{len(hybrid_results)} hybrid candidates)", reranked_results, args.show)
        # The first retrieval includes building the BM25 index (~6 s) on a cold start.
        print(f"\nLatency: retrieval {(retrieved - started) * 1000:.0f} ms | "
              f"rerank {(finished - retrieved) * 1000:.0f} ms ({len(hybrid_results)} candidates)")
    for vector_id in args.track:
        print_tracked(vector_id, dense_results, lexical_results, hybrid_results, reranked_results)


def print_section(title: str, results: list[RetrievalResult], show: int) -> None:
    """Print the first `show` results of one ranking."""
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
    if not results:
        print("(no results)")
    # results[:show] = only the first `show` items; enumerate numbers them 1, 2, 3...
    for rank, result in enumerate(results[:show], start=1):
        print(f"#{rank:<2} {result.vector_id}  score {result.score:.4f}{_fusion_detail(result)}")
        print(f"    {_citation(result)} | {_structure(result)}")
        print(f"    {_preview(result.text)}")


def print_tracked(
    vector_id: str,
    dense_results: list[RetrievalResult],
    lexical_results: list[RetrievalResult],
    hybrid_results: list[RetrievalResult],
    reranked_results: list[RetrievalResult],
) -> None:
    """Report one chunk's rank in each list (or that it is beyond the candidate depth)."""

    def rank_in(results: list[RetrievalResult]) -> str:
        # next(generator, default) returns the first match or the default.
        rank = next((position for position, result in enumerate(results, start=1)
                     if result.vector_id == vector_id), None)
        return f"#{rank}" if rank else f"not in top {len(results)}"

    # Only mention the reranked list when --rerank produced one.
    reranked_part = f" | reranked {rank_in(reranked_results)}" if reranked_results else ""
    print(f"\nTRACKED {vector_id}: dense {rank_in(dense_results)} | "
          f"lexical {rank_in(lexical_results)} | hybrid {rank_in(hybrid_results)}{reranked_part}")
    if not hybrid_results or rank_in(hybrid_results).startswith("not"):
        # A reranker only reorders hybrid candidates; it can never surface this chunk.
        print("  -> not a hybrid candidate: candidate-generation failure, not available to the reranker")


def _fusion_detail(result: RetrievalResult) -> str:
    """For hybrid/reranked results: the ranks/scores that explain the position."""
    if result.retrieval_method not in ("hybrid", "reranked"):
        return ""
    # Conditional expressions: show "-" when a retriever did not return the chunk.
    dense_part = f"#{result.dense_rank} ({result.dense_score:.4f})" if result.dense_rank else "-"
    lexical_part = f"#{result.lexical_rank} ({result.lexical_score:.2f})" if result.lexical_rank else "-"
    parts = [f"dense {dense_part}", f"lexical {lexical_part}"]
    if result.retrieval_method == "reranked":
        # Where the chunk was BEFORE reranking, with its RRF score, shown first.
        parts.insert(0, f"hybrid #{result.hybrid_rank} (rrf {result.hybrid_score:.4f})")
    return f"  [{' | '.join(parts)}]"


def _citation(result: RetrievalResult) -> str:
    """'source p159' or 'source p159-160'."""
    pages = f"p{result.page_number}"
    if result.page_end and result.page_end != result.page_number:
        pages += f"-{result.page_end}"
    return f"{result.source} {pages}"


def _structure(result: RetrievalResult) -> str:
    """The most specific structural labels this chunk carries."""
    labels = [
        result.control_enhancement or result.control_id,
        result.csf_category or result.csf_function,
        f"section {result.section}" if result.section else None,
    ]
    # Keep only labels that exist; "-" when the chunk has no structure at all.
    return ", ".join(label for label in labels if label) or "-"


def _preview(text: str) -> str:
    """The chunk body (prefix line skipped), whitespace collapsed, shortened."""
    # partition("\n") splits at the FIRST newline: (prefix, "\n", body).
    prefix, _, body = text.partition("\n")
    return " ".join((body or prefix).split())[:PREVIEW_CHARS]


if __name__ == "__main__":
    main()
