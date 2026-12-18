"""Data shapes for retrieval evaluation: ground-truth cases in, scored report out.

The dataset (data/eval/*.json) is validated against EvaluationDataset, so a
typo in the benchmark fails loudly instead of silently skewing the metrics.
"""

# datetime: the moment an evaluation ran (stored in every report).
from datetime import datetime
# Literal["a", "b"] = a type that only accepts these exact strings.
from typing import Literal

# field_validator: a custom check run on one field after normal validation.
from pydantic import BaseModel, Field, field_validator

# The only categories a case may use; a typo like "defintion" is rejected.
Category = Literal[
    "semantic",          # paraphrased question, little word overlap with the text
    "exact_identifier",  # names a control/category ID such as "AC-2" or "GV.SC"
    "definition",        # "What is X?"
    "list",              # answer is an enumeration (functions, pillars, levels...)
    "cross_section",     # answer links two parts/concepts of a document
    "document_specific", # asks what ONE named document says
]


class EvaluationCase(BaseModel):
    """One benchmark question plus the chunk IDs that genuinely answer it."""

    # pattern= is a regex the value must match, e.g. "eval-007".
    id: str = Field(pattern=r"^eval-\d{3}$")
    question: str = Field(min_length=1)
    category: Category

    # Pinecone vector IDs ("<source>-p<page>-c<chunk>") that contain the answer.
    # A list because an answer can legitimately span or repeat across chunks;
    # retrieving ANY one of them counts as a hit. min_length=1 rejects [].
    relevant_vector_ids: list[str] = Field(min_length=1)

    # PDF filenames the answer comes from (for humans and per-source analysis).
    expected_sources: list[str] = Field(min_length=1)

    # Why these chunks were chosen: what text in them answers the question.
    notes: str = ""

    # True = ground truth not fully verified yet; reported, never hidden.
    needs_review: bool = False

    # @field_validator runs this check on relevant_vector_ids after type checks.
    @field_validator("relevant_vector_ids")
    @classmethod  # validators receive the class, not an instance
    def ids_are_unique_and_non_blank(cls, ids: list[str]) -> list[str]:
        """Reject blank IDs and duplicates (a duplicate hints at a copy-paste error)."""
        if any(not vector_id.strip() for vector_id in ids):
            raise ValueError("relevant_vector_ids must not contain blank IDs")
        # A set drops duplicates, so a shorter set means something repeated.
        if len(set(ids)) != len(ids):
            raise ValueError("relevant_vector_ids contains duplicates")
        return ids


class EvaluationDataset(BaseModel):
    """The whole benchmark file: a version label plus its cases."""

    # Bump this whenever questions or ground truth change, so old and new
    # results are never compared as if they used the same benchmark.
    version: str = Field(min_length=1)
    description: str = ""
    # Pinecone namespace whose chunk IDs the ground truth refers to. Chunk IDs
    # are only meaningful for ONE chunking, so the runner refuses a mismatch.
    # None (older files like retrieval-v1) = not declared, no check.
    namespace: str | None = None
    cases: list[EvaluationCase] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def case_ids_are_unique(cls, cases: list[EvaluationCase]) -> list[EvaluationCase]:
        """Two cases with one ID would make per-question results ambiguous."""
        ids = [case.id for case in cases]
        # Set comprehension: each ID that occurs more than once, listed once.
        duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
        if duplicates:
            raise ValueError(f"Duplicate evaluation case IDs: {duplicates}")
        return cases


class EvidenceAnchor(BaseModel):
    """Where the answer to a question physically is, independent of chunking (Step 8).

    Chunk IDs change whenever chunk boundaries change; source + page + a
    verbatim quote do not. Any chunking can be mapped to its own relevant IDs.
    """

    source: str = Field(min_length=1)   # PDF filename, e.g. "nist-sp-800-53-r5.pdf"
    page: int = Field(ge=1)             # physical page the quote is printed on
    # Short verbatim answer-bearing text; min_length=10 rejects quotes so short
    # they could match by accident.
    quote: str = Field(min_length=10)


class CaseEvidence(BaseModel):
    """All evidence anchors for one benchmark question."""

    id: str = Field(pattern=r"^eval-\d{3}$")   # same IDs as the retrieval datasets
    evidence: list[EvidenceAnchor] = Field(min_length=1)


class EvidenceAnchorSet(BaseModel):
    """The whole anchors file (data/eval/evidence_anchors_v1.json)."""

    version: str = Field(min_length=1)
    description: str = ""
    cases: list[CaseEvidence] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def case_ids_are_unique(cls, cases: list[CaseEvidence]) -> list[CaseEvidence]:
        """Each question may appear only once."""
        ids = [case.id for case in cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate case IDs in evidence anchors")
        return cases


class RetrievedItem(BaseModel):
    """One ranked result for one question, kept for later diagnosis."""

    rank: int = Field(ge=1)          # 1 = best match
    vector_id: str
    score: float                     # cosine (dense), BM25 (lexical), RRF (hybrid), reranker (reranked)
    is_relevant: bool                # True if vector_id is in the ground truth
    text_preview: str                # first characters of the chunk, not the whole text
    # Step 9 hybrid diagnostics: this chunk's rank in each fused list
    # (None = not in that list, or a non-hybrid run). Defaults keep old files valid.
    dense_rank: int | None = None
    lexical_rank: int | None = None
    # Step 10: rank in the hybrid list before reranking (None for other runs).
    hybrid_rank: int | None = None


class QuestionResult(BaseModel):
    """How the retriever did on one evaluation case."""

    id: str
    question: str
    category: Category
    relevant_vector_ids: list[str]
    needs_review: bool
    # Rank of the FIRST relevant result, or None if none appeared in the top-K.
    first_relevant_rank: int | None
    # 1 / first_relevant_rank, or 0.0 when nothing relevant was retrieved.
    reciprocal_rank: float
    # {1: False, 3: True, ...}: was a relevant chunk within the first K results?
    hit_at_k: dict[int, bool]
    retrieved: list[RetrievedItem]


class MetricSummary(BaseModel):
    """Aggregate scores over a group of questions (all, or one category)."""

    question_count: int = Field(ge=0)
    # {1: 0.4, 3: 0.68, ...}: fraction of questions recalled at each K.
    recall_at_k: dict[int, float]
    # Mean of the per-question reciprocal ranks (MRR@depth).
    mrr: float


class EvaluationReport(BaseModel):
    """Everything about one evaluation run; saved as JSON for later comparison."""

    timestamp: datetime
    retriever: str              # human label, e.g. "dense / pinecone / baseline-v1"
    embedding_model: str
    pinecone_index: str
    pinecone_namespace: str
    top_k: int                  # results retrieved per question (= MRR depth)
    dataset_version: str
    question_count: int
    overall: MetricSummary
    per_category: dict[str, MetricSummary]
    questions: list[QuestionResult]
