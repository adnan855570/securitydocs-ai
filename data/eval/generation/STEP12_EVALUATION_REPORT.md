# Step 12 - End-to-End RAG Evaluation Report

Review status: **COMPLETE**. Raw results: `e2e_raw_v1.json` (sha256 `891d55663c870c9f0b36d798d439e4765ee9103e5c19c68dc462c28d7966a6ac`); datasets: `e2e_dataset_v1.json` (`0c34812b9d2f96d3c553d42a326b897608da74a026d4f89263a7d6f384ca807f`), `unsupported_dataset_v1.json` (`7ea6890b4342cdbf236ec1841c8185f0a142f97424b5fc0c8f968b2fe787ffef`).

## Executive summary

The frozen Step 11 pipeline (hybrid retrieval + bge-reranker-v2-m3 + top-5 + google/gemini-3.1-flash-lite) was run once on 25 answerable and 5 unsupported questions (30 paid generation calls, 0 errors, 0.016911 USD provider-reported). Accepted evidence reached the generator for 23/25 questions (Reachability@5). 20/25 answers are CORRECT, 3 PARTIALLY_CORRECT, 1 INCORRECT (AC-2) and 1 ABSTAINED (IA-2(1)); the two borderline judgments were decided by the owner (AC-2 enhancement content not credited for the base control; eval-011's presupposed limit credited). Every non-CORRECT answer traces back to retrieval: the missing fact's chunk was not in the top-5 (RANKING: AC-2, IR roles, lessons learned) or not a candidate at all (CANDIDATE_GENERATION: IA-2(1), AAL1). The generator stayed grounded: 111/115 reviewed claims (96.5%) are fully supported by the supplied evidence, all 78 cited source IDs were valid, all 5 unsupported questions were refused, and no answerable question with evidence in the top-5 was refused. The generation-side defects are small but instructive: AC-2's invented meaning of the Appendix C 'O/S' codes (cited to a chunk that does not support it; the same defect as the Step 11 smoke test) and minor overstatements (Tier 4 description, 'only if'). Citation correctness is the weakest number: 119/155 claim-citation relationships (76.8%) fully support their claim, 34 (21.9%) are PARTIAL and 2 (1.3%) UNSUPPORTED; most PARTIAL cases are split support, where several cited chunks each carry part of one sentence. With 25 questions, differences of one or two questions are directional only.

## Frozen architecture

Question -> dense top-20 + BM25 top-20 -> RRF (k=60) -> Pinecone bge-reranker-v2-m3 -> top-5 -> [SOURCE n] context -> `google/gemini-3.1-flash-lite` (temperature 0.0, max 600 output tokens, reasoning none, no retry, no fallback model) -> [n] citations validated against application-owned metadata. Nothing was changed for Step 12.

## Dataset and methodology

- 25 answerable questions (`e2e-v1`), 74 pre-registered required facts; 5 unsupported questions. Frozen and SHA-256 pinned before the run.
- AUTOMATED: reachability, citation-ID validity, abstention-sentence detection, tokens, cost, latency.
- HUMAN-REVIEWED: answer status, fact coverage, faithfulness, citation support, citation completeness, failure classes. No LLM judge.
- Scoring rules: see `scoring_rules` in `e2e_dataset_v1.json`.

## Retrieval reachability (AUTOMATED)

- Reachability@20 (candidate pool): 24/25 = 96.0%
- Reachability@10: 24/25 = 96.0%
- Reachability@5 (what the LLM sees): 23/25 = 92.0%

## Answer correctness and fact coverage (HUMAN-REVIEWED)

- CORRECT: 20/25 = 80.0%
- Status counts (answerable): {'CORRECT': 20, 'INCORRECT': 1, 'ABSTAINED': 1, 'PARTIALLY_CORRECT': 3}
- Mean fact coverage: 0.89 (25 questions scored, 0 pending)

## Faithfulness (HUMAN-REVIEWED)

- fully supported: 111/115 = 96.5%
- partially supported: 3/115 = 2.6%
- unsupported: 1/115 = 0.9%
- pending review: 0/115 = 0.0%

## Citations

- Citation validity (AUTOMATED): 78/78 = 100.0%; invalid citation rate: 0/78 = 0.0%
- Citation correctness, supported (HUMAN-REVIEWED): 119/155 = 76.8%
- Citation correctness, partial (HUMAN-REVIEWED): 34/155 = 21.9%
- Citation correctness, unsupported (HUMAN-REVIEWED): 2/155 = 1.3%
- Citation correctness, pending_review (HUMAN-REVIEWED): 0/155 = 0.0%
- Citation completeness (HUMAN-REVIEWED): 111/112 = 99.1%
- Support-aware citation completeness (HUMAN-REVIEWED): 105/112 = 93.8%

## Abstention (AUTOMATED detection)

- Unsupported abstention accuracy: 5/5 = 100.0%
- False-answer rate (unsupported): 0/5 = 0.0%
- False-abstention rate (answerable, evidence in top-5): 0/23 = 0.0%
- Retrieval-constrained abstentions: eval-010
- Step 11 flag vs semantic abstention disagreements: eval-010

## Failure analysis (HUMAN-REVIEWED)

- Primary failures: {'CITATION': 7, 'GENERATION': 2, 'RANKING': 3, 'CANDIDATE_GENERATION': 2, 'UNSUPPORTED_CORRECTLY_ABSTAINED': 5}
- Secondary failures: {'CITATION': 4, 'GENERATION': 1, 'CORPUS_CHUNKING': 2}

| ID | Category | First accepted rank (top-20) | In top-5 | Status | Fact coverage | Primary failure | Abstention |
|---|---|---|---|---|---|---|---|
| eval-001 | list | 1 | yes | CORRECT | 6/6 = 100.0% | None | ANSWERED |
| eval-002 | definition | 1 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| eval-003 | definition | 1 | yes | CORRECT | 2/2 = 100.0% | None | ANSWERED |
| eval-004 | list | 1 | yes | CORRECT | 4/4 = 100.0% | GENERATION | ANSWERED |
| eval-005 | definition | 1 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| eval-006 | exact_identifier | 1 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| eval-007 | exact_identifier | 10 | NO | INCORRECT | 0/8 = 0.0% | RANKING | ANSWERED |
| eval-008 | exact_identifier | 4 | yes | CORRECT | 4/4 = 100.0% | None | ANSWERED |
| eval-009 | exact_identifier | 1 | yes | CORRECT | 2/2 = 100.0% | None | ANSWERED |
| eval-010 | exact_identifier | not a candidate | NO | ABSTAINED | 0/1 = 0.0% | CANDIDATE_GENERATION | RETRIEVAL_CONSTRAINED_ABSTENTION |
| eval-011 | semantic | 3 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| eval-012 | semantic | 1 | yes | CORRECT | 1/1 = 100.0% | None | ANSWERED |
| eval-013 | list | 1 | yes | PARTIALLY_CORRECT | 3/4 = 75.0% | CANDIDATE_GENERATION | ANSWERED |
| eval-014 | document_specific | 1 | yes | CORRECT | 1/1 = 100.0% | None | ANSWERED |
| eval-015 | semantic | 1 | yes | CORRECT | 2/2 = 100.0% | GENERATION | ANSWERED |
| eval-016 | semantic | 1 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| eval-017 | definition | 1 | yes | CORRECT | 2/2 = 100.0% | None | ANSWERED |
| eval-018 | semantic | 3 | yes | CORRECT | 1/1 = 100.0% | None | ANSWERED |
| eval-019 | cross_section | 3 | yes | CORRECT | 4/4 = 100.0% | None | ANSWERED |
| eval-020 | cross_section | 1 | yes | CORRECT | 1/1 = 100.0% | None | ANSWERED |
| eval-021 | list | 1 | yes | PARTIALLY_CORRECT | 7/8 = 87.5% | RANKING | ANSWERED |
| eval-022 | semantic | 1 | yes | PARTIALLY_CORRECT | 1/2 = 50.0% | RANKING | ANSWERED |
| eval-023 | list | 1 | yes | CORRECT | 5/5 = 100.0% | None | ANSWERED |
| eval-024 | list | 1 | yes | CORRECT | 4/4 = 100.0% | CITATION | ANSWERED |
| eval-025 | document_specific | 1 | yes | CORRECT | 2/2 = 100.0% | CITATION | ANSWERED |
| unsup-001 | unsupported | - | - | ABSTAINED | - | UNSUPPORTED_CORRECTLY_ABSTAINED | TRUE_ABSTENTION |
| unsup-002 | unsupported | - | - | ABSTAINED | - | UNSUPPORTED_CORRECTLY_ABSTAINED | TRUE_ABSTENTION |
| unsup-003 | unsupported | - | - | ABSTAINED | - | UNSUPPORTED_CORRECTLY_ABSTAINED | TRUE_ABSTENTION |
| unsup-004 | unsupported | - | - | ABSTAINED | - | UNSUPPORTED_CORRECTLY_ABSTAINED | TRUE_ABSTENTION |
| unsup-005 | unsupported | - | - | ABSTAINED | - | UNSUPPORTED_CORRECTLY_ABSTAINED | TRUE_ABSTENTION |

## Category analysis

| Category | Q | Reach@5 | Correct | Mean fact coverage | Faithfulness (YES) | Citation correctness (SUPPORTED) |
|---|---|---|---|---|---|---|
| cross_section | 2 | 2/2 = 100.0% | 2/2 | 1.00 | 6/6 = 100.0% | 9/9 = 100.0% |
| definition | 4 | 4/4 = 100.0% | 4/4 | 1.00 | 20/20 = 100.0% | 23/28 = 82.1% |
| document_specific | 2 | 2/2 = 100.0% | 2/2 | 1.00 | 3/3 = 100.0% | 3/4 = 75.0% |
| exact_identifier | 5 | 3/5 = 60.0% | 3/5 | 0.60 | 32/34 = 94.1% | 30/38 = 78.9% |
| list | 6 | 6/6 = 100.0% | 4/6 | 0.94 | 27/28 = 96.4% | 30/46 = 65.2% |
| semantic | 6 | 6/6 = 100.0% | 5/6 | 0.92 | 23/24 = 95.8% | 24/30 = 80.0% |

## Tokens and cost (AUTOMATED, provider-reported)

- Generation calls: 30; cost reported for 30, unavailable for 0
- Input tokens: total 47010, mean 1567.0
- Output tokens: total 3439, mean 114.6
- Total tokens: total 50449, mean 1681.6
- Reasoning tokens: total 0
- Provider cost: total $0.0169110, mean per call $0.0005637

## Latency (AUTOMATED)

Warm = excludes each process's first question (which also builds the BM25 index). Percentiles use linear interpolation (numpy default).

| Stage | n (warm) | Mean (warm) | P50 (warm) | P95 (warm) | P50 (all) | P95 (all) | Cold first query |
|---|---|---|---|---|---|---|---|
| Retrieval + rerank | 29 | 7.07 s | 6.83 s | 8.41 s | 6.83 s | 8.91 s | 17.30 s |
| Generation | 29 | 2.64 s | 2.46 s | 4.21 s | 2.46 s | 4.18 s | 3.69 s |
| Total | 29 | 9.71 s | 9.51 s | 11.55 s | 9.52 s | 11.77 s | 20.98 s |

Errors (recorded, not retried): none

## Case studies

**1. IR-4 Incident Handling (eval-008): success.** The base control chunk p179-s0 was reranked #4, behind three IR-4 enhancements, but still inside the top-5. Gemini reproduced control items a-d, each cited [4] = p179-s0, and ignored the enhancement chunks. Fact coverage 4/4, all 4 citations SUPPORTED.

**2. Periodic password changes (eval-015): success with one overstatement.** p25-s2 at #1. The answer states 'shall not require ... periodically' [1] and the usability guidance [3], both supported. Its last sentence says verifiers must force a change 'only if' there is evidence of compromise; the source says 'SHALL force a change if there is evidence'. Facts 2/2 (CORRECT); that claim is PARTIAL; classified GENERATION (minor).

**3. IA-2(1) (eval-010): candidate-generation failure, honest abstention.** The accepted chunk p159-s3 is not among the 20 candidates (as in Steps 9-10). The top-5 held Appendix C tables and the 800-53 errata page. Gemini wrote the abstention sentence and cited only what the evidence shows (the enhancement title [1], an editorial note [3]); it did not invent the requirement. Step 11's application flag says abstained=False (citations present); the Step 12 semantic detector says True: the only flag disagreement in the run.

**4. AC-2 Account Management (eval-007): ranking failure plus a citation-support failure.** The base control p46-s0 was reranked #10 (p46-s1 #15), so only enhancements AC-2(1),(2),(4),(7) and an Appendix C table reached Gemini. The answer faithfully describes those enhancements, but expresses none of the 8 base-control facts: lifecycle, monitoring and notification appear only as AC-2(1) automation features, which the owner ruled are not interchangeable with the base control (crediting them would hide the ranking failure). Status INCORRECT, primary RANKING. It also states that Appendix C 'O' means Optional and 'S' Selected/Required: the cited chunk has no legend, so that claim is UNSUPPORTED and counted as an incorrect fact. Same defect as the Step 11 smoke run (temperature 0).

**5. Citation-support failure on a correct answer (eval-025).** The Advanced/Optimal phishing-resistant MFA facts are correct and supported by [1] (Identity table). The first sentence also cites [3], the next part of the same table (identity stores, risk assessments), which does not support it. A valid source ID can still be a wrong citation.

**6. Unsupported questions (unsup-001..005): correct refusal.** For the World Cup, egg boiling, Earth-Moon distance, ibuprofen dose and GDPR fine questions, the reranker scored every candidate below 0.02 and Gemini returned exactly the abstention sentence with no citations: 5/5.

## Known limitations

- 25 answerable + 5 unsupported questions: a small sample; one answerable question = 4 percentage points.
- The human review was performed by the same assistant that built the system (no second annotator, no inter-rater agreement); the two borderline judgments (eval-007 F4-F6, eval-011 F1) were decided by the owner.
- Reachability counts ANY accepted chunk. Multi-chunk answers (eval-013, -021, -022) 'reach' the top-5 while the chunk holding one required fact does not; the review handles those at fact level.
- The frozen failure rule requires a class for every answer with a PARTIAL citation. Of the 7 primary CITATION classes, 6 (eval-002, -005, -006, -011, -016, -024) are split support only on CORRECT answers whose claims are fully supported by their citations together; 1 (eval-025) is a genuinely unsupported citation. Read the per-question notes before treating CITATION counts as defects.
- Citation validity counts distinct source IDs per answer (78); citation correctness counts claim-citation relationships (155). Different units, both reported.
- The unsupported questions are clearly off-topic; adversarial near-domain questions (e.g. other NIST documents not in the corpus) were not tested.
- One run at temperature 0; run-to-run variance of retrieval (deep dense ranks) and of the provider was not measured.
- Latency was measured from one local machine; the cold first query (BM25 build) is reported separately.

## Engineering lessons

1. Retrieval, not generation, bounds answer quality: every non-CORRECT answer traces to a fact whose chunk never reached the top-5. Better candidate generation (IA-2(1), AAL1) and identifier-aware ranking (AC-2) would move the end-to-end score more than any prompt change.
2. A grounded prompt plus application-owned citations keeps a cheap model honest: 0 invalid source IDs, 5/5 refusals on unsupported questions, 0 false abstentions, and explicit gap statements (AAL1, IA-2(1)) instead of guesses.
3. Valid citation IDs are not correct citations: 2 of 155 relationships are UNSUPPORTED and 34 only PARTIAL. Claim-level citation review is necessary; ID validation alone overstates citation quality.
4. Step 11's abstained flag (sentence AND no citations) misses abstentions that cite context; a semantic detector based on the frozen sentence catches them (1 disagreement: eval-010).
5. Pre-registered atomic facts made the review decidable for 23/25 questions without help; the two cases that needed an owner decision involved facts expressed only indirectly (via an enhancement, or via a presupposition in the question), a rubric pattern to state explicitly in a v2.
6. Cost and latency are dominated by retrieval, not generation: about 0.00056 USD and 2.5 s per generation call versus about 6.8 s retrieval + rerank (warm P50).
7. Latency remains a production concern (about 9.5 s warm P50 end to end, 21 s for a cold process), while OpenRouter generation cost is extremely low (about 0.00056 USD per answer).

## README-ready summary

```
SecurityDocs AI - End-to-end evaluation (Step 12)
25 domain questions + 5 unsupported questions
Evidence Reachability@5: 23/25 = 92.0%
Answer correctness (CORRECT): 20/25 = 80.0%
Mean fact coverage: 0.89
Faithfulness (fully supported claims): 111/115 = 96.5%
Citation correctness (SUPPORTED relationships): 119/155 = 76.8%
Unsupported abstention accuracy: 5/5 = 100.0%
Avg provider cost/question: $0.0005637
P50 total latency: 9.52 s | P95: 11.77 s
```
