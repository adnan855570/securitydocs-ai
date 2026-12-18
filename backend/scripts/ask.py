"""Ask questions through the full Step 11 RAG pipeline and print grounded answers.

USES REAL, PAID APIs per question: 1 OpenRouter embedding + 1 Pinecone search
+ 1 Pinecone rerank call + 1 OpenRouter generation call
(google/gemini-3.1-flash-lite, temperature 0, max 600 output tokens).
Never retries and never switches to another model.

Run from the backend/ folder:

  python -m scripts.ask --question "What is AC-2 Account Management?"
  # Several questions, saved to a NEW JSON file (refuses to overwrite):
  python -m scripts.ask --question "Q1" --question "Q2" --output ../data/eval/generation/my_run.json
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.embeddings.openrouter import EmbeddingError
from app.generation.context import EVIDENCE_TOP_K, format_pages
from app.generation.llm import GENERATION_TEMPERATURE, MAX_OUTPUT_TOKENS, REASONING_EFFORT, GenerationError
from app.generation.models import RAGAnswer, SourceReference
from app.generation.pipeline import answer_question
from app.retrieval.dense import RetrievalError
from app.retrieval.reranker import RerankError
from app.vectorstore.pinecone_store import VectorStoreError

LINE = "=" * 100


def main() -> None:
    """Answer each --question in turn; optionally save all answers as JSON."""
    parser = argparse.ArgumentParser(description="Ask the SecurityDocs RAG pipeline.")
    # action="append": --question may be repeated; values are collected in a list.
    parser.add_argument("--question", action="append", required=True, help="Question (repeatable)")
    parser.add_argument("--output", type=Path, help="Optional NEW JSON file for the answers")
    args = parser.parse_args()

    # Show the per-call retrieval latency and token/cost log lines (never prompts or keys).
    logging.basicConfig(level=logging.WARNING, format="[%(name)s] %(message)s")
    for name in ("app.retrieval.reranked", "app.generation.llm"):
        logging.getLogger(name).setLevel(logging.INFO)

    # Check BEFORE spending API calls: results are never overwritten.
    if args.output and args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}; choose a new --output name.")

    answers: list[RAGAnswer] = []
    for question in args.question:
        try:
            answer = answer_question(question)
        except (ValueError, EmbeddingError, VectorStoreError, RetrievalError, RerankError,
                GenerationError, FileNotFoundError) as exc:
            raise SystemExit(f"Failed on {question!r}: {type(exc).__name__}: {exc}") from exc
        print_answer(answer)
        answers.append(answer)

    print_totals(answers)
    if args.output:
        save(answers, args.output)
        print(f"\nSaved {len(answers)} answers to {args.output}")


def print_answer(answer: RAGAnswer) -> None:
    """Question, answer, cited sources, all evidence, tokens and latency."""
    print(f"\n{LINE}\nQ: {answer.question}\n{LINE}")
    print(answer.answer)
    flags = [f"abstained={answer.abstained}", f"finish={answer.finish_reason}",
             f"retrieval={answer.retrieval_method}"]
    if answer.invalid_citation_ids:
        flags.append(f"REMOVED INVALID CITATIONS {answer.invalid_citation_ids}")
    print(f"\n[{' | '.join(flags)}]")
    print("\nCITED:")
    for source in answer.citations:
        print(f"  [{source.source_id}] {_describe(source)}")
    if not answer.citations:
        print("  (none)")
    print(f"EVIDENCE GIVEN TO {answer.generation_model} (top-{answer.evidence_count}):")
    # A set of cited numbers makes "was this one cited?" a quick lookup.
    cited = {source.source_id for source in answer.citations}
    for source in answer.retrieved_evidence:
        mark = "*" if source.source_id in cited else " "
        print(f" {mark}[{source.source_id}] {source.chunk_id} (rerank {source.rerank_score:.4f}) {_describe(source)}")
    usage, latency = answer.usage, answer.latency
    print(f"TOKENS: input {usage.input_tokens} | output {usage.output_tokens} | total {usage.total_tokens} "
          f"| reasoning {usage.reasoning_tokens} | provider cost {usage.cost}")
    print(f"LATENCY: retrieval+rerank {latency.retrieval_ms:.0f} ms | generation {latency.generation_ms:.0f} ms "
          f"| total {latency.total_ms:.0f} ms")


def print_totals(answers: list[RAGAnswer]) -> None:
    """Sum token usage over all questions (None counts as 0)."""
    if len(answers) < 2:
        return

    def total(field: str) -> float:
        # getattr(obj, "name") reads an attribute by its name; "or 0" turns None into 0.
        return sum(getattr(answer.usage, field) or 0 for answer in answers)

    calls = sum(answer.evidence_count > 0 for answer in answers)
    print(f"\n{LINE}\nTOTALS over {len(answers)} questions ({calls} generation calls)")
    print(f"input {total('input_tokens'):.0f} | output {total('output_tokens'):.0f} | "
          f"total {total('total_tokens'):.0f} | avg total/question {total('total_tokens') / len(answers):.0f} | "
          f"provider cost {total('cost'):.6f} USD")


def save(answers: list[RAGAnswer], path: Path) -> None:
    """Write the answers plus the frozen generation settings as JSON."""
    report = {
        "version": "step11-generation",
        "generation_model": answers[0].generation_model,
        "temperature": GENERATION_TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "reasoning_effort": REASONING_EFFORT,
        "evidence_top_k": EVIDENCE_TOP_K,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # model_dump(mode="json"): the Pydantic model as plain JSON-ready dicts.
        "answers": [answer.model_dump(mode="json") for answer in answers],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # mode "x" = create; fails if the file appeared in the meantime (never overwrite).
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")


def _describe(source: SourceReference) -> str:
    """'NIST SP 800-53 ... p46 | AC-2(1) | section 3.1' for a terminal line."""
    parts = [f"{source.document_title} p{format_pages(source.page_number, source.page_end)}"]
    if source.control_enhancement or source.control_id:
        parts.append(source.control_enhancement or source.control_id)
    if source.csf_category or source.csf_function:
        parts.append(source.csf_category or source.csf_function)
    if source.section:
        parts.append(f"section {source.section}")
    return " | ".join(parts)


if __name__ == "__main__":
    main()
