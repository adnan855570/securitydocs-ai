"""Step 15C.1 experiment: do Pinecone SDK 10.0.0 and 11.1.0 rank identically?

A question's embedding can differ slightly between runs, so comparing two normal runs
mixes two causes. Here each question is embedded a few times ONCE, the vectors are saved,
and exactly the same vectors go through both SDK versions. What then differs is not
caused by the embedding.

Each SDK runs in its own container image, so nothing is installed or changed:

  embed     save the vectors                    (PAID: 2 questions x 3 embeddings)
  arm       replay them through the frozen retrieval pipeline with the installed SDK
            (PAID: 6 searches + 6 reranks per SDK)
  compare   compare both arms, write the result (offline)

Run from backend/ in the matching image; every --output must be a NEW file:

  python -m scripts.compare_pinecone_sdks embed --output vectors.json
  python -m scripts.compare_pinecone_sdks arm --vectors vectors.json --output sdk10.json
  python -m scripts.compare_pinecone_sdks arm --vectors vectors.json --output sdk11.json
  python -m scripts.compare_pinecone_sdks compare --vectors vectors.json --old sdk10.json --new sdk11.json --output NEW.json
"""

import argparse
import hashlib
import json
import platform
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pinecone

from app.core.readiness import ensure_ready
from app.embeddings.openrouter import embed_text
from app.evaluation.e2e_runner import load_run
from app.generation import pipeline
from app.retrieval import dense, hybrid, lexical, reranked

RAW = Path("../data/eval/generation/e2e_raw_v1.json")
QUESTION_IDS = ("unsup-005", "eval-009")   # the two questions that differed in the 30-question run
REPEATS = 3
# Requests allowed per command. The next one is refused BEFORE it is sent.
LIMITS = {"embed": {"embeddings": 6}, "arm": {"search": 6, "rerank": 6}}


def digest(value: object) -> str:
    """SHA-256 of a value as JSON with sorted keys: equal content gives an equal hash."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record_requests(limits: dict[str, int]) -> list[dict]:
    """Record every paid request at the lowest httpx level and enforce the limits.

    Automatic retries inside the SDK pass through here too, so they cannot exceed the budget.
    """
    log: list[dict] = []
    counts: Counter = Counter()
    original = httpx.HTTPTransport.handle_request

    def guarded(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.path.rsplit("/", 1)[-1]   # "embeddings", "search", "rerank", ...
        if operation in ("embeddings", "search", "rerank"):
            counts[operation] += 1
            if counts[operation] > limits.get(operation, 0):
                raise RuntimeError(f"Call limit reached for {operation}: request not sent")
            body = json.loads(request.read())
            log.append({"operation": operation, "path": request.url.path,
                        "api_version": request.headers.get("x-pinecone-api-version"),
                        "raw_sha256": hashlib.sha256(request.content).hexdigest(),   # exact bytes
                        "content_sha256": digest(body),                              # ignores key order
                        "parameters": {key: value for key, value in body.items()
                                       if key not in ("score_by", "documents", "input")}})
        return original(self, request)

    httpx.HTTPTransport.handle_request = guarded
    return log


def save_new(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:   # "x": never overwrite
        json.dump(data, file, indent=1)
    print(f"Saved {path}")


def embed(output: Path) -> None:
    """Embed each question REPEATS times and save the exact vectors."""
    questions = {record.id: record.question for record in load_run(RAW).records if record.id in QUESTION_IDS}
    requests = record_requests(LIMITS["embed"])
    vectors: list[dict] = []
    try:
        for repeat in range(1, REPEATS + 1):        # alternate the questions between repeats
            for question_id in QUESTION_IDS:
                vector = embed_text(questions[question_id])
                vectors.append({"id": question_id, "repeat": repeat, "question": questions[question_id],
                                "sha256": digest(vector), "vector": vector})
    finally:   # keep what was paid for, also after an error
        save_new(output, {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "requests": requests, "vectors": vectors})


def rows(results: list) -> list[dict]:
    """The comparable part of a result list, in order."""
    return [{"chunk_id": r.vector_id, "score": r.score, "text_sha256": digest(r.text)} for r in results]


def arm(vectors_file: Path, output: Path) -> None:
    """Replay the saved vectors through the unchanged pipeline with the installed SDK."""
    saved = json.loads(vectors_file.read_text(encoding="utf-8"))["vectors"]
    requests = record_requests(LIMITS["arm"])
    ensure_ready()
    stages: dict[str, list[dict]] = {}

    def capture(stage: str, func: Callable) -> Callable:
        """Same call, same result; only remember what came out."""
        def wrapper(*args, **kwargs):
            results = func(*args, **kwargs)
            stages[stage] = rows(results)
            return results
        return wrapper

    dense.retrieve = capture("dense", dense.retrieve)
    lexical.retrieve = capture("bm25", lexical.retrieve)
    hybrid.fuse_results = capture("hybrid", hybrid.fuse_results)
    reranked.rerank_results = capture("final", reranked.rerank_results)

    runs: list[dict] = []
    try:
        for item in saved:
            # The only replaced step: the saved vector instead of a new embedding.
            dense.embed_text = lambda query, vector=item["vector"]: vector
            stages.clear()
            first_request = len(requests)
            results = pipeline.default_retrieve(item["question"], top_k=20)
            runs.append({"id": item["id"], "repeat": item["repeat"], "vector_sha256": digest(item["vector"]),
                         "all_reranked": all(r.retrieval_method == "reranked" for r in results),
                         "stages": dict(stages), "requests": requests[first_request:]})
    finally:
        save_new(output, {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "pinecone_sdk": pinecone.__version__, "python": platform.python_version(),
                          "request_counts": dict(Counter(r["operation"] for r in requests)), "runs": runs})


def compare_lists(old: list[dict], new: list[dict]) -> dict:
    """Same chunks in the same order? And how far apart are the scores, chunk by chunk?"""
    old_scores = {row["chunk_id"]: row["score"] for row in old}
    diffs = [abs(row["score"] - old_scores[row["chunk_id"]]) for row in new if row["chunk_id"] in old_scores]
    return {"same_ranking": [r["chunk_id"] for r in old] == [r["chunk_id"] for r in new],
            "same_texts": {r["chunk_id"]: r["text_sha256"] for r in old} == {r["chunk_id"]: r["text_sha256"] for r in new},
            "scores_changed": sum(diff > 0 for diff in diffs), "max_score_diff": max(diffs, default=None)}


def compare(vectors_file: Path, old_file: Path, new_file: Path, output: Path) -> None:
    """Pair both arms per embedding. PASS = same ranking at every stage, for every embedding."""
    vectors, old, new = (json.loads(path.read_text(encoding="utf-8")) for path in (vectors_file, old_file, new_file))
    pairs = []
    for a, b in zip(old["runs"], new["runs"], strict=True):
        if (a["id"], a["repeat"], a["vector_sha256"]) != (b["id"], b["repeat"], b["vector_sha256"]):
            raise SystemExit("The two files were not made from the same embeddings")
        pairs.append({"id": a["id"], "repeat": a["repeat"], "vector_sha256": a["vector_sha256"],
                      "stages": {stage: compare_lists(a["stages"][stage], b["stages"][stage]) for stage in a["stages"]},
                      "top5_same": [r["chunk_id"] for r in a["stages"]["final"][:5]] == [r["chunk_id"] for r in b["stages"]["final"][:5]],
                      "same_request_content": {x["operation"]: x["content_sha256"] == y["content_sha256"]
                                               for x, y in zip(a["requests"], b["requests"], strict=True)}})
    complete = len(pairs) == len(QUESTION_IDS) * REPEATS and all(r["all_reranked"] for r in old["runs"] + new["runs"])
    passed = complete and all(stage["same_ranking"] for pair in pairs for stage in pair["stages"].values())
    print(json.dumps(pairs, indent=1))
    print("PASS" if passed else "FAIL")
    save_new(output, {"experiment": "same embeddings through two Pinecone SDK versions", "passed": passed,
                      "complete": complete, "pairs": pairs, "old": old, "new": new, "embeddings": vectors})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("embed", "arm", "compare"))
    for name in ("--vectors", "--old", "--new"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():   # before any paid call
        raise SystemExit(f"Refusing to overwrite {args.output}")
    if args.command == "embed":
        embed(args.output)
    elif args.command == "arm":
        arm(args.vectors, args.output)
    else:
        compare(args.vectors, args.old, args.new, args.output)


if __name__ == "__main__":
    main()
