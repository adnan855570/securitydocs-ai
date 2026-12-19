# Retrieval experiments

How the final retrieval pipeline was chosen: one change at a time, measured on the same 25 questions, including the changes that made something worse. The numbers come from the frozen files in [`data/eval/results/`](../../data/eval/results).

## Method

- **Questions:** 25 questions with verified relevant passages, in six categories: list (6), semantic (6), exact identifier (5), definition (4), cross-section (2), document-specific (2).
- **One variable per experiment.** Each chunking variant has its own Pinecone namespace, so earlier results stay reproducible.
- **Ground truth is fixed before each run.** It is stored as evidence anchors: a document, a page and a short quote. Anchors survive a change of chunk boundaries. They reproduce both earlier datasets exactly (25 of 25 each).
- **Settings are not tuned on the results.** Constants such as BM25 `k1=1.2`, `b=0.75` and RRF `k=60` are common defaults, set in advance.
- **Results are append-only.** A bug found during analysis is documented and left for a later version, not patched into the measured one.

**Metrics.** *Hit Rate@K* is the share of questions with at least one relevant passage in the first K results. The result files call it `recall_at_k`, a historical name. It is not classic recall, which would count all relevant passages. *MRR@10* is the average of 1 divided by the rank of the first relevant passage.

**Precision.** With 25 questions, one question is 4 percentage points. Differences of one or two questions show a direction, not proof.

## Results

| Stage | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---|---|---|
| Dense baseline | 0.32 | 0.56 | 0.68 | 0.76 | 0.461 |
| + Cleaned text | 0.36 | 0.60 | 0.68 | 0.88 | 0.523 |
| + Structure-aware chunks | 0.48 | 0.76 | 0.84 | 0.88 | 0.617 |
| BM25 only (diagnostic) | 0.40 | 0.80 | 0.84 | 0.88 | 0.594 |
| Dense + BM25 with RRF | 0.56 | 0.80 | 0.80 | 0.92 | 0.683 |
| **+ Reranking (final)** | **0.76** | **0.88** | **0.92** | **0.96** | **0.814** |

MRR@10 by category shows where each step helped or hurt:

| Category (questions) | Baseline | Cleaned | Structured | BM25 | Hybrid | Reranked |
|---|---|---|---|---|---|---|
| Exact identifier (5) | 0.12 | 0.225 | 0.567 | 0.529 | **0.80** | 0.47 |
| List (6) | 0.50 | 0.54 | 0.419 | 0.533 | 0.528 | **1.00** |
| Semantic (6) | 0.372 | 0.342 | 0.556 | 0.639 | 0.485 | **0.778** |
| Definition (4) | 0.675 | 0.875 | 1.00 | 0.542 | 0.875 | **1.00** |
| Document-specific (2) | 0.50 | 0.583 | 0.75 | 1.00 | 1.00 | **1.00** |
| Cross-section (2) | **1.00** | 1.00 | 0.625 | 0.50 | 0.75 | 0.667 |

## The experiments

### 1. Dense baseline

Recursive chunks of 1,000 characters with 200 overlap, one page at a time (3,246 chunks), embedded with `text-embedding-3-small`. The right document was usually found, the right passage often was not. Exact control IDs were the weakest category: appendix tables and neighbouring controls ranked above the control itself.

### 2. Cleaning the text

Analysis of the corpus, not of the failed questions, led to rules that remove running headers, page numbers, "available free of charge" notices and table-of-contents pages. 11.6% of the characters disappeared (733 to 725 pages, 2,645 chunks).

- **Better:** 9 questions improved, Hit@10 rose to 0.88.
- **Worse:** 3 questions. Some running headers contained the document title, which had matched the wording of the question.

### 3. Structure-aware chunks

The splitter now recognises controls, control enhancements, CSF categories and numbered sections. Each chunk starts with its document and heading, and keeps page range and control ID as metadata (2,922 chunks). Chunk size and overlap stayed the same.

- **Better:** IA-2 went from not found to rank 1. Before, the heading and the requirement sat in different chunks.
- **Worse:** 8 questions. The repeated heading makes neighbouring chunks of one section compete with each other, and large tables are cut by size, not by row.
- **Known bug:** 12 chunks carry the wrong control ID, taken from an example figure in SP 800-53. It is left as measured.

### 4. Hybrid retrieval

Embeddings are good at meaning and weak at exact tokens such as `IA-2(1)`. BM25 is the opposite. Each contributes its top 20. Reciprocal Rank Fusion merges them by rank, because cosine similarity and BM25 scores are not on the same scale.

- **Better:** exact identifiers rose from 0.567 to 0.80.
- **Worse:** semantic questions fell from 0.556 to 0.485, and Hit@5 fell from 0.84 to 0.80.
- **Not solved:** IA-2(1), the question that motivated the experiment. Summary tables mention the ID next to words from the question and rank above the real passage.

### 5. Reranking

A cross-encoder (`bge-reranker-v2-m3`) reads the question together with each of the 20 candidates and orders them again.

- **Better:** 9 questions. All six list questions reached rank 1.
- **Worse:** 4 questions. Exact identifiers fell from 0.80 to 0.47. For AC-2, the control's *enhancements* rank above the control itself, because their headings repeat its title.
- **Ceiling:** a reranker cannot find what retrieval missed. 24 of 25 questions had a relevant passage among the candidates, and the reranked Hit@10 equals that ceiling.

The final pipeline uses reranking because of the overall result. The loss on exact identifiers is a real cost, and it causes the one incorrect answer in the [end-to-end evaluation](../../data/eval/generation/STEP12_EVALUATION_REPORT.md).

## Later regression checks

| Check | Result |
|---|---|
| Connection reuse and warm-up (2026-10-22) | Top 5 and top 20 identical for 30 of 30 questions |
| Pinecone SDK 10.0.0 to 11.1.0 (2026-12-19) | 29 of 30 identical, Hit Rate and MRR unchanged. The difference is one question outside the corpus |
| Same saved vectors through both SDK versions | 6 of 6 pairs identical |

The second check missed its own rule of 30 of 30 and is kept as an accepted exception. The upgrade did not cause the difference, but its cause is not known. Details: [container security report](../security/CONTAINER_SECURITY.md#retrieval-regression-with-pinecone-1110).

## What I would try next

Each of these would be a new, separate experiment:

1. Lighter headings on enhancement chunks, and a fix for the wrong control IDs.
2. A rule declared in advance that keeps a chunk whose control ID appears in the question.
3. Splitting tables by row.
4. A larger question set, so that small differences mean something.
