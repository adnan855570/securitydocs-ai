"""Step 13 retrieval regression: did the latency work change any ranking?

The Step 12 raw results (`e2e_raw_v1.json`, frozen and hash-pinned) store, per
question, the 20 reranked candidate IDs the frozen pipeline produced. That
file is the "before" ranking, so no extra "before" run is needed.

This script runs the CURRENT pipeline (`pipeline.default_retrieve`, top_k=20:
the same call the Step 12 runner made) for the same 30 questions and compares.

    strict check: the top-5 (what Gemini sees) must be identical, in order
    reported:     top-20 identity and the positions that differ (deep dense
                  ranks are known to vary slightly between runs, see Step 10)

USES REAL APIs: 30 embeddings + 30 Pinecone searches + 30 reranks. NO generation.
Run from backend/:

  python -m scripts.retrieval_regression
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from app.evaluation.e2e_runner import load_run
from app.generation import pipeline

RAW = Path("../data/eval/generation/e2e_raw_v1.json")
OUTPUT = Path("../data/eval/latency/step13_retrieval_regression.json")
TOP_GENERATION = 5   # the frozen evidence depth that reaches the LLM


def main() -> None:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUTPUT}")
    run = load_run(RAW)
    cases = []
    for record in run.records:
        frozen = [chunk.chunk_id for chunk in record.ranked_chunks]
        current = [result.vector_id for result in pipeline.default_retrieve(record.question, top_k=20)]
        # zip pairs position i of both lists; enumerate(start=1) gives 1-based ranks.
        diff = [rank for rank, (a, b) in enumerate(zip(frozen, current), start=1) if a != b]
        case = {"id": record.id, "top5_same": frozen[:TOP_GENERATION] == current[:TOP_GENERATION],
                "top20_same": frozen == current, "diff_positions": diff}
        cases.append(case)
        print(f"{record.id:<10} top-5 {'same' if case['top5_same'] else 'DIFFERENT'} | "
              f"top-20 {'same' if case['top20_same'] else 'differs at ' + str(diff)}")

    top5 = sum(case["top5_same"] for case in cases)
    top20 = sum(case["top20_same"] for case in cases)
    print(f"\nTop-5 identical: {top5}/{len(cases)} | top-20 identical: {top20}/{len(cases)}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "compared_against": str(RAW), "questions": len(cases),
              "top5_identical": top5, "top20_identical": top20, "cases": cases}
    with OUTPUT.open("x", encoding="utf-8") as file:   # "x": never overwrite
        json.dump(report, file, indent=2)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
