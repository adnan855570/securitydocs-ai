"""Step 13 latency benchmark: where does the time go in the frozen pipeline?

It runs the REAL Step 11 retrieval path (`pipeline.default_retrieve`, top_k=5)
and times each stage by wrapping the module-level functions the pipeline looks
up at call time (no pipeline code is changed, no result is altered):

    lexical.get_structured_index   BM25 corpus build (cold only; cached afterwards)
    lexical.retrieve               BM25 search (includes the build on the first call)
    dense.embed_text               query embedding (OpenRouter, includes connection setup)
    dense.get_pinecone_client      Pinecone client creation   (before optimisation)
    dense.ensure_index             index describe + validate  (before optimisation)
    dense.get_default_index        cached index handle        (after optimisation)
    dense.search_documents         Pinecone similarity search
    dense.retrieve                 whole dense side (embed + connect + search)
    hybrid.fuse_results            RRF fusion (pure Python)
    reranked.rerank_results        Pinecone rerank call + sorting
    OpenRouterLLMProvider.generate only with --generate (PAID Gemini call)

Nested stages overlap (dense.retrieve contains embed_text ...). The first run
of the process is reported separately as "cold".

USES REAL APIs: one embedding + one Pinecone search + one rerank per run;
--generate adds one Gemini call per QUESTION (max 4). Run from backend/:

  python -m scripts.latency_benchmark --label before --repeats 3
  python -m scripts.latency_benchmark --label after --repeats 3 --warmup
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import perf_counter

from app.evaluation.e2e_metrics import percentile
from app.generation import pipeline
from app.generation.llm import OpenRouterLLMProvider
from app.retrieval import dense, hybrid, lexical, reranked

QUESTIONS = (
    "What does control IR-4 Incident Handling require?",
    "Should organizations force users to change their passwords periodically?",
    "What are the five pillars of the CISA Zero Trust Maturity Model?",
    "What are the three Authentication Assurance Levels in SP 800-63B?",
)
OUTPUT_DIR = Path("../data/eval/latency")

# (module, attribute name, label): the functions to time. Missing names are skipped,
# so the same script works before and after the optimisation adds get_default_index.
TIMED = (
    (lexical, "get_structured_index", "bm25_build_or_cache"),
    (lexical, "retrieve", "lexical_retrieve"),
    (dense, "embed_text", "embed_query"),
    (dense, "get_pinecone_client", "pinecone_client"),
    (dense, "ensure_index", "pinecone_ensure_index"),
    (dense, "get_default_index", "pinecone_cached_index"),
    (dense, "search_documents", "pinecone_search"),
    (dense, "retrieve", "dense_retrieve_total"),
    (hybrid, "fuse_results", "rrf_fusion"),
    (reranked, "rerank_results", "rerank"),
)

# The real functions, remembered once, so wrappers never stack across runs.
_ORIGINALS = {(module.__name__, name): getattr(module, name) for module, name, _ in TIMED if hasattr(module, name)}
_ORIGINAL_GENERATE = OpenRouterLLMProvider.generate


def _timed(func: Callable, stage: str, samples: dict[str, list[float]]) -> Callable:
    """Wrap `func` so each call records its duration (ms) under `stage`.

    A separate factory function gives every wrapper its OWN func/stage (closures
    created directly in a loop would all see the loop's last values).
    """
    @wraps(func)
    def timed(*args, **kwargs):
        started = perf_counter()
        try:
            # Same arguments in, same result out: behaviour is unchanged.
            return func(*args, **kwargs)
        finally:
            samples[stage].append((perf_counter() - started) * 1000)
    return timed


def install_timers(samples: dict[str, list[float]]) -> None:
    """Swap each timed module attribute for its timing wrapper (setattr = assign by name)."""
    for module, name, label in TIMED:
        original = _ORIGINALS.get((module.__name__, name))
        if original is not None:
            setattr(module, name, _timed(original, label, samples))
    OpenRouterLLMProvider.generate = _timed(_ORIGINAL_GENERATE, "generation", samples)


def restore_timers() -> None:
    """Put the real functions back."""
    for (module_name, name), original in _ORIGINALS.items():
        module = next(m for m, n, _ in TIMED if m.__name__ == module_name)
        setattr(module, name, original)
    OpenRouterLLMProvider.generate = _ORIGINAL_GENERATE


def run_once(question: str, generate: bool) -> dict[str, float]:
    """One retrieval (or full answer with generate=True); returns this run's stage times."""
    samples: dict[str, list[float]] = defaultdict(list)
    install_timers(samples)
    started = perf_counter()
    try:
        if generate:
            pipeline.answer_question(question)
        else:
            pipeline.default_retrieve(question, top_k=5)
    finally:
        restore_timers()
    total = (perf_counter() - started) * 1000
    # sum(): a stage called twice in one run would be added up (none is today).
    stages = {stage: round(sum(values), 1) for stage, values in samples.items()}
    stages["answer_total" if generate else "retrieval_total"] = round(total, 1)
    return stages


def summarize(runs: list[dict]) -> dict[str, dict]:
    """Mean / P50 / P95 per stage over the WARM runs (the cold run is excluded)."""
    warm = [run["stages_ms"] for run in runs if not run["cold"]]
    summary = {}
    for stage in sorted({stage for run in warm for stage in run}):
        values = [run[stage] for run in warm if stage in run]
        summary[stage] = {"n": len(values), "mean": round(sum(values) / len(values), 1),
                          "p50": round(percentile(values, 50), 1), "p95": round(percentile(values, 95), 1)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-stage latency of the frozen retrieval pipeline.")
    parser.add_argument("--label", required=True, help="e.g. before / after (used in the file name)")
    parser.add_argument("--repeats", type=int, default=3, help="Warm passes over the 4 questions")
    parser.add_argument("--generate", action="store_true", help="Also make ONE paid Gemini call per question")
    parser.add_argument("--warmup", action="store_true", help="Run the app startup warm-up first and time it")
    args = parser.parse_args()

    output = OUTPUT_DIR / f"step13_latency_{args.label}.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")

    startup_ms = None
    if args.warmup:
        # Imported only here: the warm-up module is added by the Step 13 optimisation.
        from app.core.warmup import warm_up
        startup_ms = warm_up()
        print(f"startup warm-up (ms): {startup_ms}")

    runs = []
    first = True
    for repeat in range(args.repeats + 1):   # +1: the first pass contains the cold run
        for question in QUESTIONS:
            # Paid generation happens at most once per question (first pass only).
            generate = args.generate and repeat == 0
            stages = run_once(question, generate)
            runs.append({"question": question, "repeat": repeat, "cold": first, "generation": generate,
                         "stages_ms": stages})
            print(f"{'COLD ' if first else '     '}{question[:45]:<45} " +
                  " ".join(f"{k}={v:.0f}" for k, v in stages.items()))
            first = False

    summary = summarize(runs)
    print("\nWARM SUMMARY (ms)")
    for stage, stats in summary.items():
        print(f"  {stage:<24} n={stats['n']:<3} mean={stats['mean']:>8.1f} "
              f"p50={stats['p50']:>8.1f} p95={stats['p95']:>8.1f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"label": args.label, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "repeats": args.repeats, "startup_ms": startup_ms, "runs": runs, "warm_summary": summary}
    with output.open("x", encoding="utf-8") as file:   # "x": never overwrite a measurement
        json.dump(report, file, indent=2)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
