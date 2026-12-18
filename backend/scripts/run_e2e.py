"""Official Step 12 benchmark: the FROZEN Step 11 pipeline on 25 answerable + 5 unsupported questions.

USES REAL, PAID APIs per question: 1 OpenRouter embedding + 1 Pinecone search
+ 1 Pinecone rerank call + 1 OpenRouter generation call (google/gemini-3.1-flash-lite).
No retries, no other model. Without --confirm it only prints the plan (free).

Run from the backend/ folder:

  python -m scripts.run_e2e                      # plan only: how many paid calls
  python -m scripts.run_e2e --confirm            # run; resumes, saved questions are skipped
  python -m scripts.run_e2e --confirm --rerun eval-007   # explicit force (NOT for the official run)
"""

import argparse
import logging
from pathlib import Path

from app.core.config import settings
from app.evaluation.e2e_runner import (
    benchmark_items,
    load_e2e_dataset,
    load_run,
    load_unsupported_dataset,
    new_run,
    run_benchmark,
    same_settings,
    sha256_file,
)
from app.evaluation.runner import DatasetError

GENERATION_DIR = Path("../data/eval/generation")
DEFAULT_DATASET = GENERATION_DIR / "e2e_dataset_v1.json"
DEFAULT_UNSUPPORTED = GENERATION_DIR / "unsupported_dataset_v1.json"
DEFAULT_OUTPUT = GENERATION_DIR / "e2e_raw_v1.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 12 end-to-end RAG benchmark (paid).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--unsupported", type=Path, default=DEFAULT_UNSUPPORTED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    # store_true: the flag is False unless given. Paid calls need it explicitly.
    parser.add_argument("--confirm", action="store_true", help="Actually make the paid calls")
    # action="append": repeatable; the explicit force option for already-saved questions.
    parser.add_argument("--rerun", action="append", default=[], help="Re-run a SAVED question ID (force)")
    args = parser.parse_args()

    try:
        dataset = load_e2e_dataset(args.dataset)
        unsupported = load_unsupported_dataset(args.unsupported)
        items = benchmark_items(dataset, unsupported)
        fresh = new_run(dataset, sha256_file(args.dataset), unsupported, sha256_file(args.unsupported),
                        settings.openrouter_generation_model)
        saved = load_run(args.output)
    except DatasetError as exc:
        raise SystemExit(str(exc)) from exc

    # Resume only into a file made with the SAME datasets and settings.
    if saved is not None and not same_settings(saved, fresh):
        raise SystemExit(f"{args.output} was produced with other datasets/settings; choose a new --output.")
    run = saved or fresh

    done = {record.id for record in run.records}
    pending = [item for item in items if item.id not in done or item.id in args.rerun]
    print(f"Model: {run.generation_model} | temperature {run.temperature} | max {run.max_output_tokens} tokens "
          f"| reasoning {run.reasoning_effort} | evidence top-{run.evidence_top_k} of {run.candidate_depth} candidates")
    print(f"Questions: {len(items)} ({len(dataset.cases)} answerable + {len(unsupported.cases)} unsupported) "
          f"| already saved: {len(done)} | to run now: {len(pending)}")
    print(f"Paid OpenRouter generation calls that will be made: at most {len(pending)} "
          f"(plus {len(pending)} embedding, {len(pending)} Pinecone search and {len(pending)} rerank calls)")
    if not args.confirm:
        print("Plan only: nothing was called. Add --confirm to run.")
        return

    # Show warnings (e.g. the reranker->hybrid fallback) but not per-call INFO lines.
    logging.basicConfig(level=logging.WARNING, format="[%(name)s] %(levelname)s %(message)s")
    try:
        run = run_benchmark(items, run, args.output, rerun_ids=frozenset(args.rerun))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    errors = [record.id for record in run.records if record.status == "error"]
    costs = [r.answer.usage.cost for r in run.records if r.answer and r.answer.usage.cost is not None]
    print(f"\nSaved {len(run.records)}/{len(items)} questions to {args.output}")
    print(f"Errors (recorded, not retried): {', '.join(errors) or 'none'}")
    print(f"Provider-reported cost of saved answers: {sum(costs):.7f} USD ({len(costs)} calls reported a cost)")


if __name__ == "__main__":
    main()
