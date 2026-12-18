"""Evaluate retrieval quality against the ground-truth benchmark.

USES REAL, PAID APIs (dense, hybrid, reranked): one OpenRouter embedding per
QUESTION (~25 tiny calls) plus one Pinecone search each (reranked: plus one
Pinecone rerank call each). --retriever lexical is fully
offline. The corpus is NOT re-embedded or re-indexed.

Run from the backend/ folder:

  python -m scripts.evaluate_retrieval
  python -m scripts.evaluate_retrieval --output ../data/eval/results/my_run.json

  # Step 7 cleaned corpus (its own ground truth + namespace):
  python -m scripts.evaluate_retrieval --namespace cleaned-v1 \
      --dataset ../data/eval/retrieval_dataset_cleaned_v1.json \
      --output ../data/eval/results/cleaned_dense_v1.json

  # Step 8 structure-aware corpus (anchor-derived ground truth + its namespace):
  python -m scripts.evaluate_retrieval --namespace structured-v1 \
      --dataset ../data/eval/retrieval_dataset_structured_v1.json \
      --output ../data/eval/results/structured_dense_v1.json

  # Step 9 lexical-only BM25 (offline, no API calls) and hybrid (dense + BM25, RRF):
  python -m scripts.evaluate_retrieval --retriever lexical \
      --dataset ../data/eval/retrieval_dataset_structured_v1.json \
      --output ../data/eval/results/structured_lexical_v1.json
  python -m scripts.evaluate_retrieval --retriever hybrid \
      --dataset ../data/eval/retrieval_dataset_structured_v1.json \
      --output ../data/eval/results/structured_hybrid_v1.json

  # Step 10 hybrid top-20 reranked by Pinecone bge-reranker-v2-m3 (paid: 25
  # embeddings + 25 rerank calls of 20 documents each):
  python -m scripts.evaluate_retrieval --retriever reranked \
      --dataset ../data/eval/retrieval_dataset_structured_v1.json \
      --output ../data/eval/results/structured_hybrid_reranked_v1.json

Note: "Recall@K" here is operationally Hit@K (Success@K): a question counts
as a hit when AT LEAST ONE accepted chunk is in the top K. The name is kept
so results stay comparable with the Step 6/7 files.

Refuses to start if the output file already exists, so historical results
are never overwritten. Choose a new --output name for every new run.
"""

# argparse reads command-line flags (--dataset, --output, --top-k).
import argparse
import logging
from pathlib import Path

from app.embeddings.openrouter import EmbeddingError
from app.evaluation.metrics import EVALUATION_DEPTH
from app.evaluation.models import EvaluationReport, QuestionResult
from app.evaluation.runner import DEFAULT_TOP_K, DatasetError, RetrieveFn, load_dataset, run_evaluation, save_report
from app.retrieval import hybrid, lexical, reranked
from app.retrieval.bm25 import DEFAULT_B, DEFAULT_K1
from app.retrieval.dense import RetrievalError
from app.retrieval.fusion import DEFAULT_RRF_K
from app.retrieval.lexical import STRUCTURED_NAMESPACE
from app.retrieval.reranker import DEFAULT_RERANK_MODEL, RerankError
from app.vectorstore.pinecone_store import VectorStoreError

# Paths are relative to backend/, where every script is run from.
DEFAULT_DATASET = Path("../data/eval/retrieval_dataset_v1.json")
DEFAULT_OUTPUT = Path("../data/eval/results/baseline_dense_v1.json")

# Characters of the top result shown per miss (keeps the terminal readable).
PREVIEW_CHARS = 110

LINE = "=" * 44


def main() -> None:
    """Parse arguments, run the benchmark, print a summary and save the report."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval with Recall@K and MRR.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Results per question (>= 10)")
    # None = the configured PINECONE_NAMESPACE (baseline-v1).
    parser.add_argument("--namespace", help="Pinecone namespace to evaluate, e.g. cleaned-v1")
    # Step 9: which retrieval strategy to evaluate. choices= rejects anything else.
    parser.add_argument(
        "--retriever", choices=("dense", "lexical", "hybrid", "reranked"), default="dense",
        help="dense (default), lexical (BM25, offline), hybrid (dense + BM25 with RRF) or "
             "reranked (hybrid top-20 + reranker); all but dense only work on structured-v1",
    )
    args = parser.parse_args()

    # Step 10: print one line per question with reranker latency and rerank units.
    logging.basicConfig(level=logging.WARNING, format="[%(name)s] %(message)s")
    for name in ("app.retrieval.reranked", "app.retrieval.reranker"):
        logging.getLogger(name).setLevel(logging.INFO)

    # Check BEFORE spending API calls: an existing result must never be replaced.
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing results: {args.output}\nUse --output with a new filename.")

    try:
        dataset = load_dataset(args.dataset)
        # Unpacking a 3-tuple: retrieve function (None = dense), label, namespace.
        retrieve_fn, retriever_name, namespace = choose_retriever(args.retriever, args.namespace)
        report = run_evaluation(
            dataset, retrieve_fn=retrieve_fn, top_k=args.top_k,
            retriever_name=retriever_name, namespace=namespace,
        )
    except (DatasetError, ValueError, EmbeddingError, VectorStoreError, RetrievalError, RerankError,
            FileNotFoundError) as exc:
        # SystemExit with a message prints it and exits with code 1.
        raise SystemExit(f"Evaluation failed: {exc}") from exc

    print_summary(report)
    print_misses(report)

    save_report(report, args.output)
    print(f"\nSaved results to {args.output}")


def choose_retriever(name: str, namespace: str | None) -> tuple[RetrieveFn | None, str | None, str | None]:
    """Map --retriever to (retrieve function, report label, namespace).

    Dense returns (None, None, namespace): the runner's existing defaults, so
    dense runs behave exactly as before Step 9. Lexical and hybrid search the
    structured corpus, so they refuse any other namespace.
    """
    if name == "dense":
        return None, None, namespace
    if namespace not in (None, STRUCTURED_NAMESPACE):
        raise ValueError(f"--retriever {name} searches the {STRUCTURED_NAMESPACE} corpus, not '{namespace}'")
    if name == "lexical":
        return lexical.retrieve, f"lexical / bm25 k1={DEFAULT_K1} b={DEFAULT_B} / {STRUCTURED_NAMESPACE}", STRUCTURED_NAMESPACE
    label = (f"hybrid / rrf k={DEFAULT_RRF_K} depth={hybrid.DEFAULT_CANDIDATE_DEPTH} "
             f"(dense pinecone + bm25) / {STRUCTURED_NAMESPACE}")
    if name == "hybrid":
        return hybrid.retrieve, label, STRUCTURED_NAMESPACE
    # reranked: default fallback_to_hybrid=False, so a reranker failure stops the
    # run instead of silently scoring plain hybrid results as "reranked".
    label = (f"reranked / pinecone {DEFAULT_RERANK_MODEL} over top-{reranked.DEFAULT_RERANK_CANDIDATES} "
             f"of {label}")
    return reranked.retrieve, label, STRUCTURED_NAMESPACE


def print_summary(report: EvaluationReport) -> None:
    """Print run metadata, overall metrics and per-category metrics."""
    print(LINE)
    print("SecurityDocs Retrieval Evaluation")
    print(LINE)
    print(f"\nRetriever:       {report.retriever}")
    print(f"Embedding model: {report.embedding_model}")
    print(f"Index:           {report.pinecone_index}")
    print(f"Namespace:       {report.pinecone_namespace}")
    print(f"Dataset:         {report.dataset_version}")
    print(f"Questions:       {report.question_count}\n")

    # .items() yields (K, value) pairs; "Recall@1:" is padded to line up with "Recall@10:".
    for k, recall in report.overall.recall_at_k.items():
        print(f"{f'Recall@{k}:':<11}{recall:.2f}")  # :.2f = two decimal places
    print(f"{f'MRR@{EVALUATION_DEPTH}:':<11}{report.overall.mrr:.2f}")

    print("\nBy category       (n) |  R@1  R@3  R@5 R@10 |  MRR")
    for category, summary in report.per_category.items():
        # :>4.2f = right-aligned in 4 characters, two decimals.
        recalls = " ".join(f"{value:>4.2f}" for value in summary.recall_at_k.values())
        print(f"  {category:<17} {summary.question_count:>2} | {recalls} | {summary.mrr:.2f}")


def print_misses(report: EvaluationReport) -> None:
    """List every question whose first relevant result was NOT ranked #1."""
    # Questions answered perfectly (rank 1) are not interesting here.
    misses = [question for question in report.questions if question.first_relevant_rank != 1]
    print(f"\nMISS / LOW RANK ({len(misses)} of {report.question_count})")
    for question in misses:
        print_question(question)


def print_question(question: QuestionResult) -> None:
    """Show one miss: question, first relevant rank and what ranked #1 instead."""
    # A None rank means no relevant chunk appeared anywhere in the top-K.
    rank = question.first_relevant_rank or f"MISS (not in top {len(question.retrieved)})"
    print(f"\n{question.id} [{question.category}]")
    print(f"Question: {question.question}")
    print(f"First relevant rank: {rank}")
    if question.retrieved:
        top = question.retrieved[0]
        # split() + join collapses newlines/extra spaces so the preview is one line.
        preview = " ".join(top.text_preview.split())[:PREVIEW_CHARS]
        print(f"Top result: {top.vector_id} (score {top.score:.4f})")
        print(f'  "{preview}..."')
    print(f"Expected: {', '.join(question.relevant_vector_ids)}")


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
