"""Step 12 review workflow (offline, free): datasets, review template, review sheets, metrics, report.

Run from the backend/ folder:

  python -m scripts.e2e_review dataset                 # validate + print the frozen rubric and hashes
  python -m scripts.e2e_review template                # raw results -> NEW review template (never overwrites)
  python -m scripts.e2e_review show --id eval-008      # one review sheet: reference, facts, answer, top-5 evidence
  python -m scripts.e2e_review validate                # raw + review consistency checks
  python -m scripts.e2e_review metrics --section all   # overall|category|failures|cost|tokens|latency|abstention
  python -m scripts.e2e_review report                  # write STEP12_EVALUATION_REPORT.md (NEW file)
"""

import argparse
from pathlib import Path

from app.evaluation.e2e_models import RawRun, ReviewFile
from app.evaluation.e2e_report import build_review_template, compute_metrics, render_report, validate_review
from app.evaluation.e2e_runner import load_e2e_dataset, load_run, load_unsupported_dataset, sha256_file
from app.evaluation.runner import DatasetError
from app.generation.context import format_pages

GENERATION_DIR = Path("../data/eval/generation")
DATASET = GENERATION_DIR / "e2e_dataset_v1.json"
UNSUPPORTED = GENERATION_DIR / "unsupported_dataset_v1.json"
RAW = GENERATION_DIR / "e2e_raw_v1.json"
REVIEW = GENERATION_DIR / "e2e_review_v1.json"
REPORT = GENERATION_DIR / "STEP12_EVALUATION_REPORT.md"
SECTIONS = ("overall", "category", "failures", "cost", "tokens", "latency", "abstention")
LINE = "=" * 100


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 12 review workflow (offline).")
    # add_subparsers: "python -m scripts.e2e_review <command>" style CLI.
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dataset")
    commands.add_parser("template")
    show = commands.add_parser("show")
    show.add_argument("--id", required=True)
    commands.add_parser("validate")
    metrics = commands.add_parser("metrics")
    metrics.add_argument("--section", choices=(*SECTIONS, "all"), default="all")
    commands.add_parser("report")
    args = parser.parse_args()

    try:
        # Dict of functions: pick the one named by the command and call it.
        {"dataset": cmd_dataset, "template": cmd_template, "show": lambda: cmd_show(args.id),
         "validate": cmd_validate, "metrics": lambda: cmd_metrics(args.section), "report": cmd_report}[args.command]()
    except (DatasetError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


def _load_review() -> ReviewFile:
    if not REVIEW.exists():
        raise FileNotFoundError(f"{REVIEW} does not exist yet (run the 'template' command first)")
    return ReviewFile.model_validate_json(REVIEW.read_text(encoding="utf-8"))


def _load_raw() -> RawRun:
    run = load_run(RAW)
    if run is None:
        raise FileNotFoundError(f"{RAW} does not exist yet (run scripts.run_e2e --confirm)")
    return run


def cmd_dataset() -> None:
    """Validate both frozen datasets and print the rubric for human inspection."""
    dataset, unsupported = load_e2e_dataset(DATASET), load_unsupported_dataset(UNSUPPORTED)
    for case in dataset.cases:
        print(f"\n{case.id} [{case.category}] {case.question}")
        print(f"  REFERENCE: {case.reference_answer}")
        for fact in case.required_facts:
            print(f"  {fact.id}: {fact.fact}")
        for variant in case.acceptable_variants:
            print(f"  variant: {variant}")
        print(f"  accepted chunks: {', '.join(case.accepted_chunk_ids)}")
    print("\nUNSUPPORTED:")
    for case in unsupported.cases:
        print(f"  {case.id} [{case.topic}] {case.question}")
    facts = sum(len(case.required_facts) for case in dataset.cases)
    print(f"\n{dataset.version}: {len(dataset.cases)} answerable questions, {facts} required facts | "
          f"{unsupported.version}: {len(unsupported.cases)} unsupported questions")
    print(f"sha256 {DATASET.name}: {sha256_file(DATASET)}")
    print(f"sha256 {UNSUPPORTED.name}: {sha256_file(UNSUPPORTED)}")


def cmd_template() -> None:
    """Create the review file from the raw results (refuses to overwrite a review)."""
    if REVIEW.exists():
        raise SystemExit(f"Refusing to overwrite {REVIEW}")
    review = build_review_template(_load_raw(), load_e2e_dataset(DATASET), sha256_file(RAW))
    with REVIEW.open("x", encoding="utf-8") as file:   # "x" = create only
        file.write(review.model_dump_json(indent=2) + "\n")
    print(f"Wrote {REVIEW} ({len(review.questions)} questions, status TEMPLATE)")


def cmd_show(question_id: str) -> None:
    """Everything a reviewer needs for one question, from the frozen files only."""
    dataset, run = load_e2e_dataset(DATASET), _load_raw()
    # next(generator, None): the first match, or None if there is none.
    record = next((r for r in run.records if r.id == question_id), None)
    if record is None:
        raise SystemExit(f"No raw record {question_id}")
    case = next((c for c in dataset.cases if c.id == question_id), None)
    print(f"{LINE}\n{record.id}: {record.question}\n{LINE}")
    if case:
        print(f"REFERENCE: {case.reference_answer}")
        for fact in case.required_facts:
            print(f"  {fact.id}: {fact.fact}")
        for variant in case.acceptable_variants:
            print(f"  variant: {variant}")
        print(f"ACCEPTED: {', '.join(case.accepted_chunk_ids)} | first accepted rank (top-20): "
              f"{record.first_accepted_rank} | top-5: {record.reached_top5} | top-10: {record.reached_top10} "
              f"| top-20: {record.reached_top20}")
    if record.status == "error":
        print(f"ERROR {record.error_type}: {record.error_message}")
        return
    answer = record.answer
    print(f"\nANSWER (application_abstained={record.application_abstained}, "
          f"semantic_abstention={record.semantic_abstention}, invalid citations={answer.invalid_citation_ids}):")
    print(answer.answer)
    print(f"\nCITED: {[s.source_id for s in answer.citations]}")
    accepted = set(case.accepted_chunk_ids) if case else set()
    # zip pairs each source's metadata with the exact text the model saw.
    for source, text in zip(answer.retrieved_evidence, record.evidence_texts):
        mark = "ACCEPTED" if source.chunk_id in accepted else ""
        print(f"\n--- [SOURCE {source.source_id}] {source.chunk_id} p{format_pages(source.page_number, source.page_end)} "
              f"rerank {source.rerank_score:.4f} {mark}\n{text}")


def cmd_validate() -> None:
    dataset, run = load_e2e_dataset(DATASET), _load_raw()
    print(f"raw: {len(run.records)} records, {sum(r.status == 'error' for r in run.records)} errors, "
          f"dataset sha matches: {run.dataset_sha256 == sha256_file(DATASET)}, "
          f"unsupported sha matches: {run.unsupported_sha256 == sha256_file(UNSUPPORTED)}")
    review = _load_review()
    print(f"review: status {review.status}, raw sha matches: {review.raw_sha256 == sha256_file(RAW)}")
    problems = validate_review(review, run, dataset)
    print("\n".join(problems) if problems else "review is consistent with the raw results and the dataset")


def cmd_metrics(section: str) -> None:
    """Print the aggregates (AUTOMATED and HUMAN-REVIEWED labels as in the report)."""
    m = compute_metrics(_load_raw(), _load_review())
    show = SECTIONS if section == "all" else (section,)
    group = m["answerable"]
    if "overall" in show:
        print("OVERALL")
        for k, ratio in group["reachability"].items():
            print(f"  [AUTOMATED] Evidence Reachability@{k}: {ratio}")
        print(f"  [HUMAN-REVIEWED] Answer correctness: {m['answer_correctness']} | status counts: {m['answer_status']}")
        print(f"  [HUMAN-REVIEWED] Mean fact coverage: {group['mean_fact_coverage']} "
              f"({group['fact_coverage_scored']} scored, {group['fact_coverage_pending']} pending)")
        for name, ratio in m["faithfulness"].items():
            print(f"  [HUMAN-REVIEWED] Faithfulness {name}: {ratio}")
        print(f"  [AUTOMATED] Citation validity: {m['citation_validity']} | invalid rate: {m['invalid_citation_rate']}")
        for name, ratio in m["citation_correctness"].items():
            print(f"  [HUMAN-REVIEWED] Citation correctness {name}: {ratio}")
        for name, ratio in m["citation_completeness"].items():
            print(f"  [HUMAN-REVIEWED] Citation completeness {name}: {ratio}")
    if "category" in show:
        print("CATEGORIES")
        for name, g in m["categories"].items():
            print(f"  {name:<18} Q={g['questions']} reach@5 {g['reachability'][5]} | status {g['answer_status']} "
                  f"| coverage {g['mean_fact_coverage']} | faithful {g['faithfulness']['fully_supported']} "
                  f"| citations supported {g['citation_correctness']['supported']}")
    if "failures" in show:
        print(f"FAILURES primary {dict(m['failures']['primary'])} | secondary {dict(m['failures']['secondary'])}")
    if "abstention" in show:
        print(f"ABSTENTION unsupported accuracy {m['unsupported_abstention_accuracy']} | false answers "
              f"{m['false_answer_rate']} | false abstentions {m['false_abstention_rate']} | retrieval-constrained "
              f"{m['retrieval_constrained_abstentions']} | flag disagreements {m['abstention_flag_disagreements']}")
    if "tokens" in show:
        print(f"TOKENS {m['tokens']}")
    if "cost" in show:
        print(f"COST {m['cost']}")
    if "latency" in show:
        for stage, data in m["latency"].items():
            print(f"LATENCY {stage}: all {data['all']} | warm {data['warm']} | cold {data['cold']}")


def cmd_report() -> None:
    if REPORT.exists():
        raise SystemExit(f"Refusing to overwrite {REPORT}; delete it first to regenerate.")
    hashes = {"raw": sha256_file(RAW), "dataset": sha256_file(DATASET), "unsupported": sha256_file(UNSUPPORTED)}
    text = render_report(load_e2e_dataset(DATASET), _load_raw(), _load_review(), hashes)
    with REPORT.open("x", encoding="utf-8") as file:
        file.write(text)
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
