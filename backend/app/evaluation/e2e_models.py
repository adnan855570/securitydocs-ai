"""Data shapes for the Step 12 end-to-end RAG evaluation.

Three kinds of files, kept strictly apart:

1. Datasets (frozen BEFORE any generation call, SHA-256 pinned):
   e2e_dataset_v1.json         25 answerable questions + reference answers + required facts
   unsupported_dataset_v1.json  5 questions the corpus cannot answer
2. Raw results (what the system actually produced; never edited by review):
   e2e_raw_v1.json
3. Human review (judgments about the raw results, stored separately):
   e2e_review_v1.json

Literal["A", "B"] types only accept those exact strings, so a typo such as
"SUPORTED" fails validation instead of silently skewing a metric.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.evaluation.models import Category, EvidenceAnchor
from app.generation.models import RAGAnswer

# "NEEDS_REVIEW" appears in every judgment type: a reviewer who is not sure
# writes it instead of guessing, and metrics refuse to treat it as a score.
NEEDS_REVIEW = "NEEDS_REVIEW"

AnswerStatus = Literal["CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "ABSTAINED", "NEEDS_REVIEW"]
# Is one required fact expressed (correctly) in the answer?
FactJudgement = Literal["YES", "NO", "NEEDS_REVIEW"]
# Is one claim supported by the evidence that was actually given to the model?
ClaimSupport = Literal["YES", "PARTIAL", "NO", "NEEDS_REVIEW"]
# Does one cited chunk support the claim it is attached to?
CitationSupport = Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED", "NEEDS_REVIEW"]
FailureClass = Literal[
    "CANDIDATE_GENERATION",            # accepted evidence not in the hybrid top-20
    "RANKING",                         # in the top-20 but not in the top-5 given to the LLM
    "GENERATION",                      # evidence reached the LLM, the answer is still wrong/incomplete
    "CITATION",                        # content fine, but a citation does not support its claim
    "CORPUS_CHUNKING",                 # the chunk representation itself blocks a good answer
    "BENCHMARK_AMBIGUITY",             # the frozen expectation itself is questionable
    "UNSUPPORTED_CORRECTLY_ABSTAINED", # unsupported question, system refused: not a failure
    "OTHER",
]


def _unique(ids: list[str], what: str) -> None:
    """Raise if an ID repeats (a duplicate makes per-item results ambiguous)."""
    # Set comprehension: every ID seen more than once, listed once.
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    if duplicates:
        raise ValueError(f"Duplicate {what}: {duplicates}")


# --- Frozen datasets ------------------------------------------------------------------

class RequiredFact(BaseModel):
    """One atomic fact a complete answer must express (from the corpus, never outside knowledge)."""

    id: str = Field(pattern=r"^F\d+$")   # "F1", "F2", ...
    fact: str = Field(min_length=5)


class E2ECase(BaseModel):
    """One answerable benchmark question with its pre-registered rubric."""

    id: str = Field(pattern=r"^eval-\d{3}$")    # the same IDs as the retrieval benchmark
    question: str = Field(min_length=1)
    category: Category
    # Literal[True]: this dataset only holds questions the corpus CAN answer.
    expected_answerable: Literal[True] = True
    reference_answer: str = Field(min_length=10)
    required_facts: list[RequiredFact] = Field(min_length=1)
    # Pre-registered rules for wording that still counts (only where genuinely needed).
    acceptable_variants: list[str] = []
    # Copied from evidence_anchors_v1.json / retrieval_dataset_structured_v1.json;
    # a test proves the copies are identical, so the frozen files stay the source.
    evidence_anchors: list[EvidenceAnchor] = Field(min_length=1)
    accepted_chunk_ids: list[str] = Field(min_length=1)
    notes: str = ""

    @field_validator("required_facts")
    @classmethod
    def fact_ids_are_unique(cls, facts: list[RequiredFact]) -> list[RequiredFact]:
        _unique([fact.id for fact in facts], "required fact IDs")
        return facts


class E2EDataset(BaseModel):
    """The answerable benchmark file (data/eval/generation/e2e_dataset_v1.json)."""

    version: str = Field(min_length=1)
    description: str = ""
    namespace: str
    # The answer-status / fact / claim rules, written down before the run.
    scoring_rules: dict[str, str] = {}
    cases: list[E2ECase] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def case_ids_are_unique(cls, cases: list[E2ECase]) -> list[E2ECase]:
        _unique([case.id for case in cases], "case IDs")
        return cases


class UnsupportedCase(BaseModel):
    """A question outside the NIST/CISA corpus: the correct behaviour is to abstain."""

    id: str = Field(pattern=r"^unsup-\d{3}$")
    question: str = Field(min_length=1)
    expected_answerable: Literal[False] = False
    topic: str = Field(min_length=1)
    # Why the corpus cannot answer it (checked against the chunks before freezing).
    rationale: str = Field(min_length=1)


class UnsupportedDataset(BaseModel):
    """The unsupported-question file (data/eval/generation/unsupported_dataset_v1.json)."""

    version: str = Field(min_length=1)
    description: str = ""
    cases: list[UnsupportedCase] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def case_ids_are_unique(cls, cases: list[UnsupportedCase]) -> list[UnsupportedCase]:
        _unique([case.id for case in cases], "case IDs")
        return cases


# --- Raw results (automated, immutable after the run) -----------------------------------

class RankedChunk(BaseModel):
    """One of the 20 reranked candidates (only IDs and scores, no text)."""

    rank: int = Field(ge=1)
    chunk_id: str
    score: float                       # reranker score (RRF score if the hybrid fallback ran)
    hybrid_rank: int | None = None
    is_accepted: bool                  # True if it is an accepted evidence chunk for this case


class RawRecord(BaseModel):
    """Everything the frozen pipeline produced for one question."""

    id: str
    question: str
    category: Category | None = None   # None for unsupported questions
    expected_answerable: bool
    status: Literal["ok", "error"]
    # Set when status == "error" (e.g. a provider timeout). Never retried automatically.
    error_type: str | None = None
    error_message: str | None = None
    started_utc: str
    # True for the first question run in a process: it pays for the BM25 index build
    # (cold start), so latency statistics can report it separately.
    process_first_query: bool
    # The full reranked top-20 (= the hybrid candidate pool, reordered).
    ranked_chunks: list[RankedChunk] = []
    accepted_chunk_ids: list[str] = []
    # Rank (1-20) of the first accepted chunk, None if no accepted chunk is a candidate.
    first_accepted_rank: int | None = None
    # Reachability: did accepted evidence reach the top 20 / 10 / 5? None = unsupported question.
    reached_top20: bool | None = None
    reached_top10: bool | None = None
    reached_top5: bool | None = None
    # Exact chunk texts given to the LLM (top-5), so review needs no re-run.
    evidence_texts: list[str] = []
    answer: RAGAnswer | None = None
    # Step 11's flag (exact sentence AND no citations) vs the Step 12 detector
    # (exact sentence anywhere). They can disagree; both are kept.
    application_abstained: bool | None = None
    semantic_abstention: bool | None = None
    # Milliseconds. retrieval = hybrid + rerank; total = retrieval + the rest of answer_question.
    retrieval_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float | None = None


class RawRun(BaseModel):
    """The raw results file: frozen settings + one record per question."""

    version: str
    generation_model: str
    temperature: float
    max_output_tokens: int
    reasoning_effort: str
    evidence_top_k: int
    candidate_depth: int
    dataset_version: str
    dataset_sha256: str
    unsupported_version: str
    unsupported_sha256: str
    created_utc: str
    records: list[RawRecord] = []

    @field_validator("records")
    @classmethod
    def record_ids_are_unique(cls, records: list[RawRecord]) -> list[RawRecord]:
        _unique([record.id for record in records], "raw record IDs")
        return records


# --- Human review (separate file; never rewrites raw output) ----------------------------

class FactReview(BaseModel):
    fact_id: str = Field(pattern=r"^F\d+$")
    expressed: FactJudgement = NEEDS_REVIEW
    note: str = ""


class CitationReview(BaseModel):
    """Does cited source [citation_id] (= chunk_id) support the claim?"""

    citation_id: int = Field(ge=1)
    chunk_id: str
    support: CitationSupport = NEEDS_REVIEW


class ClaimReview(BaseModel):
    """One meaningful factual claim in the generated answer."""

    claim: str = Field(min_length=1)
    # False only for statements that need no evidence (e.g. "the evidence does not say X").
    requires_citation: bool = True
    # Supported by the evidence ACTUALLY supplied to the model (faithfulness)?
    supported_by_evidence: ClaimSupport = NEEDS_REVIEW
    # One entry per [n] attached to the claim; empty = uncited claim.
    citations: list[CitationReview] = []
    note: str = ""


class QuestionReview(BaseModel):
    id: str
    answer_status: AnswerStatus = NEEDS_REVIEW
    facts: list[FactReview] = []       # empty for unsupported questions
    # Claims in the answer that contradict the corpus.
    incorrect_fact_count: int = Field(default=0, ge=0)
    claims: list[ClaimReview] = []
    # Automated hint from reachability; the reviewer confirms or overrides it.
    suggested_failure: FailureClass | None = None
    # None = no failure (a CORRECT answer with supported citations).
    primary_failure: FailureClass | Literal["NEEDS_REVIEW"] | None = NEEDS_REVIEW
    secondary_failures: list[FailureClass] = []
    notes: str = ""

    @field_validator("facts")
    @classmethod
    def fact_ids_are_unique(cls, facts: list[FactReview]) -> list[FactReview]:
        _unique([fact.fact_id for fact in facts], "reviewed fact IDs")
        return facts


class ReviewFile(BaseModel):
    """The review artifact (data/eval/generation/e2e_review_v1.json)."""

    version: str
    raw_sha256: str                    # the exact raw file this review judges
    status: Literal["TEMPLATE", "IN_PROGRESS", "COMPLETE"]
    reviewer: str = ""
    questions: list[QuestionReview]
    # Report prose (executive summary, case studies, lessons) written after the review.
    narrative: dict[str, str] = {}

    @field_validator("questions")
    @classmethod
    def question_ids_are_unique(cls, questions: list[QuestionReview]) -> list[QuestionReview]:
        _unique([question.id for question in questions], "review question IDs")
        return questions
