"""Step 12 end-to-end metrics: pure functions, no files, no network.

AUTOMATED metrics (computed from raw results only):
    evidence reachability @5/@10/@20, citation-ID validity, abstention-sentence
    detection, tokens, provider cost, latency.
HUMAN-REVIEWED metrics (computed from the review file; NEEDS_REVIEW is never scored):
    answer status, fact coverage, faithfulness, citation support (correctness),
    citation completeness, failure classes.

Every percentage is carried as a Ratio (numerator / denominator) so reports can
always show what it was computed over, e.g. "23/25 = 92.0%".
"""

import math
# Counter: a dict that counts things, e.g. Counter(["a", "a", "b"]) -> {"a": 2, "b": 1}.
from collections import Counter
from collections.abc import Iterable, Sequence
# dataclass(frozen=True): a small read-only value class; __init__ is generated for us.
from dataclasses import dataclass

from app.evaluation.e2e_models import NEEDS_REVIEW, ClaimReview, FactReview, QuestionReview, RawRecord
from app.evaluation.metrics import first_relevant_rank, is_hit_at_k
from app.generation.context import ABSTENTION_MESSAGE

# Reachability depths: 5 = what the LLM sees, 10 = the retrieval benchmark depth,
# 20 = the whole hybrid candidate pool the reranker reorders.
REACHABILITY_KS = (5, 10, 20)

# The frozen Step 11 sentence without its final period, lower-cased, so "...evidence"
# followed by "." or ":" or nothing still matches.
_ABSTENTION_KEY = ABSTENTION_MESSAGE.rstrip(".").lower()


@dataclass(frozen=True)
class Ratio:
    """A fraction that remembers its denominator (0/0 has no value, not 0%)."""

    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return None if self.denominator == 0 else self.numerator / self.denominator

    def __str__(self) -> str:
        # :.1% formats 0.923 as "92.3%".
        return f"{self.numerator}/{self.denominator} = " + ("n/a" if self.value is None else f"{self.value:.1%}")

    def as_dict(self) -> dict:
        return {"numerator": self.numerator, "denominator": self.denominator, "value": self.value}


# --- Automated: reachability and abstention ----------------------------------------------

def reachability(ranked_ids: Sequence[str], accepted_ids: Iterable[str]) -> tuple[int | None, dict[int, bool]]:
    """First accepted rank within the ranked list, and whether it is within 5 / 10 / 20.

    Reachability@5 tells us whether the generator had any chance to answer from
    the accepted evidence: only the top 5 are put into the prompt.
    """
    # depth=len(...): search the WHOLE candidate list, not only the top 10.
    rank = first_relevant_rank(ranked_ids, set(accepted_ids), depth=len(ranked_ids))
    return rank, {k: is_hit_at_k(rank, k) for k in REACHABILITY_KS}


def is_semantic_abstention(answer_text: str) -> bool:
    """True if the answer contains the frozen abstention sentence anywhere.

    Unlike Step 11's `abstained` flag this ignores citations, so "I could not
    establish that ... [then cited context]" (IA-2(1) in Step 11) counts.
    " ".join(text.split()) collapses line breaks so a wrapped sentence still matches.
    """
    return _ABSTENTION_KEY in " ".join(answer_text.split()).lower()


def abstention_outcome(expected_answerable: bool, semantic_abstention: bool, reached_top5: bool | None) -> str:
    """Classify one answer's abstention behaviour.

    TRUE_ABSTENTION / FALSE_ANSWER                      unsupported questions
    FALSE_ABSTENTION                                    answerable, evidence in top-5, refused
    RETRIEVAL_CONSTRAINED_ABSTENTION                    answerable, evidence NOT in top-5, refused
    ANSWERED                                            answerable, did not refuse
    """
    if not expected_answerable:
        return "TRUE_ABSTENTION" if semantic_abstention else "FALSE_ANSWER"
    if not semantic_abstention:
        return "ANSWERED"
    # Refusing is the honest outcome when the evidence never reached the model.
    return "FALSE_ABSTENTION" if reached_top5 else "RETRIEVAL_CONSTRAINED_ABSTENTION"


def suggest_failure(record: RawRecord) -> str | None:
    """Automated failure HINT from reachability (the reviewer confirms or overrides)."""
    if not record.expected_answerable:
        return "UNSUPPORTED_CORRECTLY_ABSTAINED" if record.semantic_abstention else "GENERATION"
    if not record.reached_top20:
        return "CANDIDATE_GENERATION"   # nothing to rerank: retrieval never found it
    if not record.reached_top5:
        return "RANKING"                # found, but ranked below what the LLM receives
    return None                         # evidence reached the LLM: only review can tell


def citation_validity(records: Iterable[RawRecord]) -> tuple[Ratio, Ratio]:
    """(valid / all citation references, invalid / all) over the answers.

    A reference = one distinct source number cited in one answer. Invalid numbers
    were already removed from the text by Step 11 and listed in invalid_citation_ids,
    so they are counted from that list.
    """
    valid = invalid = 0
    for record in records:
        if record.answer is not None:
            valid += len(record.answer.citations)
            invalid += len(record.answer.invalid_citation_ids)
    return Ratio(valid, valid + invalid), Ratio(invalid, valid + invalid)


# --- Human-reviewed: facts, claims, citations ---------------------------------------------

def fact_coverage(facts: Sequence[FactReview]) -> Ratio | None:
    """Required facts expressed / required facts; None while any fact is NEEDS_REVIEW."""
    if not facts or any(fact.expressed == NEEDS_REVIEW for fact in facts):
        return None
    return Ratio(sum(fact.expressed == "YES" for fact in facts), len(facts))


def claim_support_counts(claims: Iterable[ClaimReview]) -> Counter:
    """How many claims are supported by the supplied evidence: YES / PARTIAL / NO / NEEDS_REVIEW."""
    return Counter(claim.supported_by_evidence for claim in claims)


def faithfulness(claims: Sequence[ClaimReview]) -> dict[str, Ratio]:
    """Fully supported claims / reviewed claims; PARTIAL is reported separately, never as 0.5.

    Claims still marked NEEDS_REVIEW are left out of the denominator (and reported).
    """
    counts = claim_support_counts(claims)
    reviewed = counts["YES"] + counts["PARTIAL"] + counts["NO"]
    return {
        "fully_supported": Ratio(counts["YES"], reviewed),
        "partially_supported": Ratio(counts["PARTIAL"], reviewed),
        "unsupported": Ratio(counts["NO"], reviewed),
        "pending_review": Ratio(counts[NEEDS_REVIEW], len(claims)),
    }


def citation_correctness(claims: Sequence[ClaimReview]) -> dict[str, Ratio]:
    """Claim-citation relationships judged SUPPORTED / PARTIAL / UNSUPPORTED.

    One relationship = one [n] attached to one claim. "Did [3] exist?" is citation
    VALIDITY (automated); "does [3] say what the claim says?" is CORRECTNESS (here).
    """
    # Nested generator: every citation of every claim.
    counts = Counter(citation.support for claim in claims for citation in claim.citations)
    judged = counts["SUPPORTED"] + counts["PARTIAL"] + counts["UNSUPPORTED"]
    return {
        "supported": Ratio(counts["SUPPORTED"], judged),
        "partial": Ratio(counts["PARTIAL"], judged),
        "unsupported": Ratio(counts["UNSUPPORTED"], judged),
        "pending_review": Ratio(counts[NEEDS_REVIEW], judged + counts[NEEDS_REVIEW]),
    }


def citation_completeness(claims: Sequence[ClaimReview]) -> dict[str, Ratio]:
    """Of the claims that need evidence: how many carry a citation, and a SUPPORTING one?"""
    needing = [claim for claim in claims if claim.requires_citation]
    cited = sum(bool(claim.citations) for claim in needing)
    # any(...): at least one attached citation was judged SUPPORTED.
    supported = sum(any(c.support == "SUPPORTED" for c in claim.citations) for claim in needing)
    return {
        "cited": Ratio(cited, len(needing)),
        "support_aware": Ratio(supported, len(needing)),
    }


# --- Automated: latency, tokens, cost ------------------------------------------------------

def percentile(values: Sequence[float], p: float) -> float | None:
    """The p-th percentile (0-100) with linear interpolation between closest ranks.

    Same method as numpy's default and Excel's PERCENTILE.INC: for sorted values
    v[0..n-1], position = (n-1) * p/100; interpolate between the two neighbours.
    P50 is the median; P95 is the value 95% of observations are at or below.
    """
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    # fraction = how far position sits between the two neighbouring values.
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def latency_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    """Count, mean, P50 (median) and P95 of a list of durations."""
    return {
        "n": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
    }


def latency_summary(records: Sequence[RawRecord]) -> dict[str, dict]:
    """Latency per stage for all answered questions, warm questions, and the cold first query.

    Warm = excludes each process's first question, which also builds the BM25 index.
    """
    answered = [record for record in records if record.status == "ok"]
    summary: dict[str, dict] = {}
    for stage in ("retrieval_ms", "generation_ms", "total_ms"):
        # getattr(record, "retrieval_ms") reads the field named by the string.
        values = [getattr(r, stage) for r in answered if getattr(r, stage) is not None]
        warm = [getattr(r, stage) for r in answered if getattr(r, stage) is not None and not r.process_first_query]
        cold = [getattr(r, stage) for r in answered if getattr(r, stage) is not None and r.process_first_query]
        summary[stage] = {"all": latency_stats(values), "warm": latency_stats(warm), "cold": cold}
    return summary


def token_summary(records: Sequence[RawRecord]) -> dict[str, dict]:
    """Total and mean of each token count over the answers that reported it."""
    summary: dict[str, dict] = {}
    for field in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens"):
        values = [getattr(r.answer.usage, field) for r in records
                  if r.answer is not None and getattr(r.answer.usage, field) is not None]
        summary[field] = {
            "total": sum(values),
            "mean": sum(values) / len(values) if values else None,
            "reported": len(values),
        }
    return summary


def cost_summary(records: Sequence[RawRecord]) -> dict[str, float | int | None]:
    """Provider-reported cost only; a missing cost is counted as unavailable, never estimated."""
    # Only answers that actually made an LLM call (evidence_count > 0) can have a cost.
    calls = [r for r in records if r.answer is not None and r.answer.evidence_count > 0]
    costs = [r.answer.usage.cost for r in calls if r.answer.usage.cost is not None]
    return {
        "generation_calls": len(calls),
        "cost_reported": len(costs),
        "cost_unavailable": len(calls) - len(costs),
        "total_usd": sum(costs),
        "mean_usd_per_call": sum(costs) / len(costs) if costs else None,
    }


# --- Aggregation over reviewed questions ------------------------------------------------------

def answer_status_counts(reviews: Iterable[QuestionReview]) -> Counter:
    return Counter(review.answer_status for review in reviews)


def failure_counts(reviews: Iterable[QuestionReview]) -> dict[str, Counter]:
    """Primary and secondary failure classes (None = no failure)."""
    reviews = list(reviews)
    return {
        "primary": Counter(review.primary_failure for review in reviews if review.primary_failure is not None),
        "secondary": Counter(failure for review in reviews for failure in review.secondary_failures),
    }


def mean_fact_coverage(reviews: Iterable[QuestionReview]) -> tuple[float | None, int, int]:
    """Mean of per-question fact coverage, plus (questions scored, questions pending)."""
    coverages = [fact_coverage(review.facts) for review in reviews if review.facts]
    scored = [c.value for c in coverages if c is not None]
    pending = sum(c is None for c in coverages)
    return (sum(scored) / len(scored) if scored else None), len(scored), pending


def group_summary(records: Sequence[RawRecord], reviews: dict[str, QuestionReview]) -> dict:
    """The per-group numbers used for the overall and per-category tables."""
    group_reviews = [reviews[r.id] for r in records if r.id in reviews]
    claims = [claim for review in group_reviews for claim in review.claims]
    coverage, scored, pending = mean_fact_coverage(group_reviews)
    return {
        "questions": len(records),
        "reachability": {k: Ratio(sum(bool(getattr(r, f"reached_top{k}")) for r in records), len(records))
                         for k in REACHABILITY_KS},
        "answer_status": dict(answer_status_counts(group_reviews)),
        "mean_fact_coverage": coverage,
        "fact_coverage_scored": scored,
        "fact_coverage_pending": pending,
        "faithfulness": faithfulness(claims),
        "citation_correctness": citation_correctness(claims),
        "citation_completeness": citation_completeness(claims),
    }


def category_summaries(records: Sequence[RawRecord], reviews: dict[str, QuestionReview]) -> dict[str, dict]:
    """group_summary for each benchmark category of the answerable questions."""
    categories = sorted({r.category for r in records if r.category is not None})
    return {name: group_summary([r for r in records if r.category == name], reviews) for name in categories}
