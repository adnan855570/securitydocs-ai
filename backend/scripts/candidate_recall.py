"""Candidate Recall@20: is the right evidence among the hybrid candidates at all? (Step 10)

The reranker only reorders the hybrid top-20, so this is its ceiling:
- candidate hit  -> the reranker MAY fix the ranking (a ranking problem)
- candidate miss -> the reranker CANNOT fix it (a candidate-generation problem)

Candidate Recall@20 = share of questions with >= 1 accepted chunk in the hybrid
top-20 (Hit@20, same "Recall" convention as the benchmark). Not a final metric.

USES REAL, PAID APIs: one embedding + one Pinecone search per question (no
reranking). Writes nothing. Run from the backend/ folder:

  python -m scripts.candidate_recall
  # Also show each question's final rank from a reranked result file:
  python -m scripts.candidate_recall --reranked ../data/eval/results/structured_hybrid_reranked_v1.json
"""

import argparse
import json
from pathlib import Path

from app.embeddings.openrouter import EmbeddingError
from app.evaluation.metrics import first_relevant_rank
from app.evaluation.runner import DatasetError, load_dataset
from app.retrieval import hybrid
from app.retrieval.dense import RetrievalError
from app.retrieval.lexical import STRUCTURED_NAMESPACE
from app.retrieval.reranked import DEFAULT_RERANK_CANDIDATES
from app.vectorstore.pinecone_store import VectorStoreError

DEFAULT_DATASET = Path("../data/eval/retrieval_dataset_structured_v1.json")


def main() -> None:
    """Retrieve the hybrid candidates per question and report where the evidence is."""
    parser = argparse.ArgumentParser(description="Candidate Recall of the hybrid candidate set.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--depth", type=int, default=DEFAULT_RERANK_CANDIDATES, help="Candidates per question")
    parser.add_argument("--reranked", type=Path, help="Optional reranked result JSON to show final ranks")
    args = parser.parse_args()

    try:
        dataset = load_dataset(args.dataset)
        if dataset.namespace != STRUCTURED_NAMESPACE:
            raise DatasetError(f"Hybrid candidates come from {STRUCTURED_NAMESPACE}; dataset is for {dataset.namespace}")
        final_ranks = _load_final_ranks(args.reranked) if args.reranked else {}

        print(f"{'id':<9} {'category':<18} {'hybrid rank (top-' + str(args.depth) + ')':<22} final")
        hits = 0
        misses = []
        for case in dataset.cases:
            candidates = hybrid.retrieve(case.question, top_k=args.depth)
            # depth=args.depth: look through ALL candidates, not only the top 10.
            rank = first_relevant_rank([c.vector_id for c in candidates], case.relevant_vector_ids, depth=args.depth)
            hits += rank is not None  # True counts as 1
            if rank is None:
                misses.append(case.id)
            shown = rank if rank is not None else "NOT A CANDIDATE"
            # .get(..., "") prints nothing when no reranked file was given.
            final = final_ranks.get(case.id, "")
            print(f"{case.id:<9} {case.category:<18} {str(shown):<22} {final}")
    except (DatasetError, ValueError, EmbeddingError, VectorStoreError, RetrievalError, FileNotFoundError) as exc:
        raise SystemExit(f"Candidate recall failed: {exc}") from exc

    total = len(dataset.cases)
    print(f"\nCandidate Recall@{args.depth}: {hits}/{total} = {hits / total:.2f}")
    print(f"Candidate-generation failures (reranker cannot fix): {', '.join(misses) or 'none'}")


def _load_final_ranks(path: Path) -> dict[str, str]:
    """question ID -> final first-relevant rank ("miss" if none) from a result file."""
    report = json.loads(path.read_text(encoding="utf-8"))
    # Dict comprehension; "or 'miss'" replaces a None rank with a readable word.
    return {question["id"]: str(question["first_relevant_rank"] or "miss") for question in report["questions"]}


if __name__ == "__main__":
    main()
