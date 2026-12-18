"""Step 12 review workflow and report: template -> human review -> metrics -> Markdown.

    build_review_template(run, dataset)  a review file with every judgment = NEEDS_REVIEW,
                                         except what is deterministic (pure abstentions)
    validate_review(review, run, dataset) problems that would make the metrics wrong
    compute_metrics(run, review)         every aggregate in one plain dict
    render_report(...)                   STEP12_EVALUATION_REPORT.md text

Nothing here calls a model: human judgments come only from the review file.
"""

import re
from collections import Counter

from app.evaluation.e2e_metrics import (
    Ratio,
    abstention_outcome,
    category_summaries,
    citation_completeness,
    citation_correctness,
    citation_validity,
    cost_summary,
    failure_counts,
    faithfulness,
    fact_coverage,
    group_summary,
    latency_summary,
    suggest_failure,
    token_summary,
)
from app.evaluation.e2e_models import (
    NEEDS_REVIEW,
    CitationReview,
    ClaimReview,
    E2EDataset,
    FactReview,
    QuestionReview,
    RawRecord,
    RawRun,
    ReviewFile,
)
from app.generation.citations import CITATION_PATTERN, cited_ids
from app.generation.context import ABSTENTION_MESSAGE
from app.generation.models import RAGAnswer

REVIEW_VERSION = "e2e-review-v1"

# Sentence boundary: after . ! or ? (optionally followed by citation markers) and
# whitespace, before the next sentence. (?<=...) looks behind without consuming text.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\-•])")


# --- Review template ---------------------------------------------------------------------------

def split_claims(answer: RAGAnswer) -> list[ClaimReview]:
    """Candidate claims: one per line/sentence, with its [n] markers mapped to chunk IDs.

    Only a STARTING POINT for the reviewer, who merges, splits or deletes claims
    and judges each one; every judgment starts as NEEDS_REVIEW.
    """
    chunk_of = {source.source_id: source.chunk_id for source in answer.retrieved_evidence}
    claims: list[ClaimReview] = []
    for line in answer.answer.splitlines():
        for piece in _SENTENCE_SPLIT.split(line.strip()):
            # Text without markers and list bullets; skip pieces with nothing factual left.
            bare = CITATION_PATTERN.sub("", piece).strip(" -*•:")
            if len(bare) < 3:
                continue
            citations = [CitationReview(citation_id=n, chunk_id=chunk_of[n]) for n in cited_ids(piece) if n in chunk_of]
            claims.append(ClaimReview(claim=piece.strip(), citations=citations))
    return claims


def _is_pure_abstention(record: RawRecord) -> bool:
    """The answer is exactly the frozen sentence with no citation: no claim to judge."""
    return (record.answer is not None and not record.answer.citations
            and " ".join(record.answer.answer.split()) == ABSTENTION_MESSAGE)


def build_review_template(run: RawRun, dataset: E2EDataset, raw_sha256: str) -> ReviewFile:
    """One QuestionReview per raw record; deterministic parts pre-filled, the rest NEEDS_REVIEW."""
    facts_of = {case.id: case.required_facts for case in dataset.cases}
    questions = []
    for record in run.records:
        facts = [FactReview(fact_id=fact.id) for fact in facts_of.get(record.id, [])]
        hint = suggest_failure(record)
        if _is_pure_abstention(record):
            # Deterministic: the answer IS the abstention sentence, so nothing was expressed.
            facts = [fact.model_copy(update={"expressed": "NO"}) for fact in facts]
            unsupported_ok = not record.expected_answerable
            questions.append(QuestionReview(
                id=record.id, answer_status="ABSTAINED", facts=facts, claims=[], suggested_failure=hint,
                # An unsupported question correctly refused needs no human judgment.
                primary_failure=hint if unsupported_ok else NEEDS_REVIEW,
                notes="Pure abstention (pre-filled automatically)." if unsupported_ok else ""))
            continue
        claims = split_claims(record.answer) if record.answer else []
        questions.append(QuestionReview(id=record.id, facts=facts, claims=claims, suggested_failure=hint))
    return ReviewFile(version=REVIEW_VERSION, raw_sha256=raw_sha256, status="TEMPLATE", questions=questions)


# --- Validation ----------------------------------------------------------------------------------

def _judgments(review: QuestionReview) -> list[str]:
    """Every judgment value in one question's review (to find NEEDS_REVIEW)."""
    values = [review.answer_status, str(review.primary_failure)]
    values += [fact.expressed for fact in review.facts]
    values += [claim.supported_by_evidence for claim in review.claims]
    values += [citation.support for claim in review.claims for citation in claim.citations]
    return values


def validate_review(review: ReviewFile, run: RawRun, dataset: E2EDataset) -> list[str]:
    """Problems that would make the metrics wrong (empty list = consistent)."""
    problems: list[str] = []
    records = {record.id: record for record in run.records}
    facts_of = {case.id: {fact.id for fact in case.required_facts} for case in dataset.cases}
    if {q.id for q in review.questions} != set(records):
        problems.append("review question IDs differ from the raw record IDs")
    for question in review.questions:
        record = records.get(question.id)
        if record is None:
            continue
        if {fact.fact_id for fact in question.facts} != facts_of.get(question.id, set()):
            problems.append(f"{question.id}: reviewed facts differ from the dataset's required facts")
        # The chunk each supplied source number really pointed to.
        chunk_of = {s.source_id: s.chunk_id for s in record.answer.retrieved_evidence} if record.answer else {}
        for claim in question.claims:
            for citation in claim.citations:
                if chunk_of.get(citation.citation_id) != citation.chunk_id:
                    problems.append(f"{question.id}: [{citation.citation_id}] is not chunk {citation.chunk_id}")
        if review.status == "COMPLETE" and NEEDS_REVIEW in _judgments(question):
            problems.append(f"{question.id}: still has NEEDS_REVIEW but the review is marked COMPLETE")
        coverage = fact_coverage(question.facts)
        if question.answer_status == "CORRECT" and (coverage is None or coverage.value != 1 or question.incorrect_fact_count):
            problems.append(f"{question.id}: CORRECT requires every fact YES and no incorrect fact")
    return problems


# --- Metrics ---------------------------------------------------------------------------------------

def compute_metrics(run: RawRun, review: ReviewFile) -> dict:
    """All aggregates of the report in one dict (Ratio values keep their denominators)."""
    reviews = {question.id: question for question in review.questions}
    ok = [r for r in run.records if r.status == "ok"]
    answerable = [r for r in ok if r.expected_answerable]
    unsupported = [r for r in ok if not r.expected_answerable]
    all_claims = [claim for q in review.questions for claim in q.claims]

    outcomes = {r.id: abstention_outcome(r.expected_answerable, bool(r.semantic_abstention), r.reached_top5)
                for r in ok}
    counts = Counter(outcomes.values())
    reached5 = [r for r in answerable if r.reached_top5]
    status = Counter(reviews[r.id].answer_status for r in answerable if r.id in reviews)
    valid, invalid = citation_validity(ok)
    return {
        "questions": len(run.records),
        "errors": [r.id for r in run.records if r.status == "error"],
        "answerable": group_summary(answerable, reviews),
        "answer_correctness": Ratio(status["CORRECT"], len(answerable)),
        "answer_status": dict(status),
        # Claim/citation metrics over ALL answers (an unsupported question that is
        # answered anyway contributes claims too).
        "faithfulness": faithfulness(all_claims),
        "citation_correctness": citation_correctness(all_claims),
        "citation_completeness": citation_completeness(all_claims),
        "citation_validity": valid,
        "invalid_citation_rate": invalid,
        "abstention_outcomes": outcomes,
        "unsupported_abstention_accuracy": Ratio(counts["TRUE_ABSTENTION"], len(unsupported)),
        "false_answer_rate": Ratio(counts["FALSE_ANSWER"], len(unsupported)),
        "false_abstention_rate": Ratio(counts["FALSE_ABSTENTION"], len(reached5)),
        "retrieval_constrained_abstentions": [i for i, o in outcomes.items() if o == "RETRIEVAL_CONSTRAINED_ABSTENTION"],
        "abstention_flag_disagreements": [r.id for r in ok if r.application_abstained != r.semantic_abstention],
        "categories": category_summaries(answerable, reviews),
        "failures": failure_counts(review.questions),
        "tokens": token_summary(ok),
        "cost": cost_summary(ok),
        "latency": latency_summary(run.records),
    }


# --- Markdown ----------------------------------------------------------------------------------------

def _secs(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def _usd(value: float | None) -> str:
    # 7 decimals: per-question costs are fractions of a cent.
    return "unavailable" if value is None else f"${value:.7f}"


def _narrative(review: ReviewFile, key: str) -> str:
    return review.narrative.get(key, "_Not written yet (review in progress)._")


def _question_rows(run: RawRun, review: ReviewFile, metrics: dict) -> list[str]:
    reviews = {q.id: q for q in review.questions}
    rows = ["| ID | Category | First accepted rank (top-20) | In top-5 | Status | Fact coverage | Primary failure | Abstention |",
            "|---|---|---|---|---|---|---|---|"]
    for record in run.records:
        question = reviews.get(record.id)
        coverage = fact_coverage(question.facts) if question and question.facts else None
        rank = record.first_accepted_rank if record.expected_answerable else "-"
        rows.append(
            f"| {record.id} | {record.category or 'unsupported'} | {rank if rank is not None else 'not a candidate'} "
            f"| {'-' if record.reached_top5 is None else ('yes' if record.reached_top5 else 'NO')} "
            f"| {question.answer_status if question else '?'} | {coverage or '-'} "
            f"| {question.primary_failure if question else '?'} | {metrics['abstention_outcomes'].get(record.id, record.status)} |")
    return rows


def _category_rows(metrics: dict) -> list[str]:
    rows = ["| Category | Q | Reach@5 | Correct | Mean fact coverage | Faithfulness (YES) | Citation correctness (SUPPORTED) |",
            "|---|---|---|---|---|---|---|"]
    for name, group in metrics["categories"].items():
        coverage = group["mean_fact_coverage"]
        rows.append(f"| {name} | {group['questions']} | {group['reachability'][5]} "
                    f"| {group['answer_status'].get('CORRECT', 0)}/{group['questions']} "
                    f"| {'pending' if coverage is None else f'{coverage:.2f}'} "
                    f"| {group['faithfulness']['fully_supported']} | {group['citation_correctness']['supported']} |")
    return rows


def _latency_rows(metrics: dict) -> list[str]:
    rows = ["| Stage | n (warm) | Mean (warm) | P50 (warm) | P95 (warm) | P50 (all) | P95 (all) | Cold first query |",
            "|---|---|---|---|---|---|---|---|"]
    for stage, label in (("retrieval_ms", "Retrieval + rerank"), ("generation_ms", "Generation"), ("total_ms", "Total")):
        data = metrics["latency"][stage]
        warm, every = data["warm"], data["all"]
        cold = ", ".join(_secs(v) for v in data["cold"]) or "n/a"
        rows.append(f"| {label} | {warm['n']} | {_secs(warm['mean'])} | {_secs(warm['p50'])} | {_secs(warm['p95'])} "
                    f"| {_secs(every['p50'])} | {_secs(every['p95'])} | {cold} |")
    return rows


def readme_block(metrics: dict, answerable_count: int, unsupported_count: int) -> str:
    """Short README-ready summary (every percentage with its denominator)."""
    group = metrics["answerable"]
    total = metrics["latency"]["total_ms"]["all"]
    coverage = group["mean_fact_coverage"]
    return "\n".join([
        "SecurityDocs AI - End-to-end evaluation (Step 12)",
        f"{answerable_count} domain questions + {unsupported_count} unsupported questions",
        f"Evidence Reachability@5: {group['reachability'][5]}",
        f"Answer correctness (CORRECT): {metrics['answer_correctness']}",
        f"Mean fact coverage: {'pending' if coverage is None else f'{coverage:.2f}'}",
        f"Faithfulness (fully supported claims): {metrics['faithfulness']['fully_supported']}",
        f"Citation correctness (SUPPORTED relationships): {metrics['citation_correctness']['supported']}",
        f"Unsupported abstention accuracy: {metrics['unsupported_abstention_accuracy']}",
        f"Avg provider cost/question: {_usd(metrics['cost']['mean_usd_per_call'])}",
        f"P50 total latency: {_secs(total['p50'])} | P95: {_secs(total['p95'])}",
    ])


def render_report(dataset: E2EDataset, run: RawRun, review: ReviewFile, hashes: dict[str, str]) -> str:
    """The full Markdown report. Labels each metric AUTOMATED or HUMAN-REVIEWED."""
    m = compute_metrics(run, review)
    group = m["answerable"]
    unsupported_count = sum(not r.expected_answerable for r in run.records)
    tokens, cost = m["tokens"], m["cost"]
    coverage = group["mean_fact_coverage"]
    failures = m["failures"]
    lines = [
        "# Step 12 - End-to-End RAG Evaluation Report",
        "",
        f"Review status: **{review.status}**. Raw results: `e2e_raw_v1.json` (sha256 `{hashes.get('raw', '?')}`); "
        f"datasets: `e2e_dataset_v1.json` (`{hashes.get('dataset', '?')}`), "
        f"`unsupported_dataset_v1.json` (`{hashes.get('unsupported', '?')}`).",
        "",
        "## Executive summary", "", _narrative(review, "executive_summary"), "",
        "## Frozen architecture", "",
        f"Question -> dense top-20 + BM25 top-20 -> RRF (k=60) -> Pinecone bge-reranker-v2-m3 -> top-{run.evidence_top_k} "
        f"-> [SOURCE n] context -> `{run.generation_model}` (temperature {run.temperature}, max {run.max_output_tokens} "
        f"output tokens, reasoning {run.reasoning_effort}, no retry, no fallback model) -> [n] citations validated "
        "against application-owned metadata. Nothing was changed for Step 12.",
        "",
        "## Dataset and methodology", "",
        f"- {len(dataset.cases)} answerable questions (`{dataset.version}`), "
        f"{sum(len(c.required_facts) for c in dataset.cases)} pre-registered required facts; "
        f"{unsupported_count} unsupported questions. Frozen and SHA-256 pinned before the run.",
        "- AUTOMATED: reachability, citation-ID validity, abstention-sentence detection, tokens, cost, latency.",
        "- HUMAN-REVIEWED: answer status, fact coverage, faithfulness, citation support, citation completeness, "
        "failure classes. No LLM judge.",
        "- Scoring rules: see `scoring_rules` in `e2e_dataset_v1.json`.",
        "",
        "## Retrieval reachability (AUTOMATED)", "",
        f"- Reachability@20 (candidate pool): {group['reachability'][20]}",
        f"- Reachability@10: {group['reachability'][10]}",
        f"- Reachability@5 (what the LLM sees): {group['reachability'][5]}",
        "",
        "## Answer correctness and fact coverage (HUMAN-REVIEWED)", "",
        f"- CORRECT: {m['answer_correctness']}",
        f"- Status counts (answerable): {m['answer_status']}",
        f"- Mean fact coverage: {'pending' if coverage is None else f'{coverage:.2f}'} "
        f"({group['fact_coverage_scored']} questions scored, {group['fact_coverage_pending']} pending)",
        "",
        "## Faithfulness (HUMAN-REVIEWED)", "",
        *[f"- {name.replace('_', ' ')}: {ratio}" for name, ratio in m["faithfulness"].items()],
        "",
        "## Citations", "",
        f"- Citation validity (AUTOMATED): {m['citation_validity']}; invalid citation rate: {m['invalid_citation_rate']}",
        *[f"- Citation correctness, {name} (HUMAN-REVIEWED): {ratio}" for name, ratio in m["citation_correctness"].items()],
        f"- Citation completeness (HUMAN-REVIEWED): {m['citation_completeness']['cited']}",
        f"- Support-aware citation completeness (HUMAN-REVIEWED): {m['citation_completeness']['support_aware']}",
        "",
        "## Abstention (AUTOMATED detection)", "",
        f"- Unsupported abstention accuracy: {m['unsupported_abstention_accuracy']}",
        f"- False-answer rate (unsupported): {m['false_answer_rate']}",
        f"- False-abstention rate (answerable, evidence in top-5): {m['false_abstention_rate']}",
        f"- Retrieval-constrained abstentions: {', '.join(m['retrieval_constrained_abstentions']) or 'none'}",
        f"- Step 11 flag vs semantic abstention disagreements: {', '.join(m['abstention_flag_disagreements']) or 'none'}",
        "",
        "## Failure analysis (HUMAN-REVIEWED)", "",
        f"- Primary failures: {dict(failures['primary'])}",
        f"- Secondary failures: {dict(failures['secondary'])}",
        "",
        *_question_rows(run, review, m),
        "",
        "## Category analysis", "",
        *_category_rows(m),
        "",
        "## Tokens and cost (AUTOMATED, provider-reported)", "",
        f"- Generation calls: {cost['generation_calls']}; cost reported for {cost['cost_reported']}, "
        f"unavailable for {cost['cost_unavailable']}",
        f"- Input tokens: total {tokens['input_tokens']['total']}, mean {tokens['input_tokens']['mean'] or 0:.1f}",
        f"- Output tokens: total {tokens['output_tokens']['total']}, mean {tokens['output_tokens']['mean'] or 0:.1f}",
        f"- Total tokens: total {tokens['total_tokens']['total']}, mean {tokens['total_tokens']['mean'] or 0:.1f}",
        f"- Reasoning tokens: total {tokens['reasoning_tokens']['total']}",
        f"- Provider cost: total {_usd(cost['total_usd'])}, mean per call {_usd(cost['mean_usd_per_call'])}",
        "",
        "## Latency (AUTOMATED)", "",
        "Warm = excludes each process's first question (which also builds the BM25 index). "
        "Percentiles use linear interpolation (numpy default).",
        "",
        *_latency_rows(m),
        "",
        f"Errors (recorded, not retried): {', '.join(m['errors']) or 'none'}",
        "",
        "## Case studies", "", _narrative(review, "case_studies"), "",
        "## Known limitations", "", _narrative(review, "known_limitations"), "",
        "## Engineering lessons", "", _narrative(review, "engineering_lessons"), "",
        "## README-ready summary", "", "```", readme_block(m, len(dataset.cases), unsupported_count), "```", "",
    ]
    return "\n".join(lines)
