# CLAUDE.md

Working rules for AI coding assistants and contributors. Read this before changing anything. For the project itself, see [README.md](README.md).

## Project

SecurityDocs AI answers questions about five NIST and CISA standards, using only passages retrieved from them, with page-level citations. It is a deployed portfolio project **and a learning project: the owner reads the code line by line.** Readable, commented code is a requirement.

Status: complete and in maintenance. Do not add features without a request.

## Architecture in short

```text
Browser -> Next.js page (frontend/)
Browser -> FastAPI (backend/), directly, not through Next.js
  request checks -> client identity -> quota and global limit (Redis) -> paid work:
  dense top 20 (Pinecone) + BM25 top 20 (in memory) -> RRF -> reranker -> top 5 -> LLM -> citation check
```

| Path | Content |
|---|---|
| `backend/app/api/` | Routes: `/api/query`, `/api/quota`, `/api/corpus` |
| `backend/app/core/` | Settings with production checks, readiness check, warm-up |
| `backend/app/ingestion/` | PDF loading, cleaning, both chunkers, corpus fingerprints |
| `backend/app/retrieval/` | Dense, BM25, fusion, hybrid, reranking |
| `backend/app/generation/` | Prompt, model call, citation parsing |
| `backend/app/security/` | Quota, client identity, request guard, headers |
| `backend/app/evaluation/`, `backend/scripts/` | Metrics, benchmark runners, tools |
| `frontend/src/` | `app/`, `components/`, `lib/`, `proxy.ts` (CSP nonce) |
| `data/eval/` | **Frozen** questions, evidence and results |
| `docs/` | Evaluation and security reports, screenshots |

## Commands

Backend, from `backend/` with the virtual environment active:

```bash
pip install -r requirements-dev.txt -c constraints.txt
python -m pytest -q                      # offline, no paid calls
python -m scripts.fetch_corpus --check   # are the five PDFs present and unchanged?
uvicorn app.main:app --no-proxy-headers --port 8000
bandit -r app scripts
```

Frontend, from `frontend/`:

```bash
npm ci
npm run lint && npm run typecheck && npm test && npm run build
npm run dev      # or, after a build: npm start
```

Everything with Docker, from the root: `docker compose up --build`.

Expected: 741 backend tests with the PDFs (738 plus 3 skipped without them) and 88 frontend tests. Update the numbers in `README.md` when they change.

## Rules that must not be broken

### Costs

- **Never make a paid call without the owner's approval.** Paid: every question, embeddings, reranking, indexing, and the scripts `index_corpus`, `search_corpus`, `ask`, `run_e2e`, `evaluate_retrieval`, `retrieval_regression`, `latency_benchmark`, `candidate_recall`, `compare_retrieval`, `compare_pinecone_sdks`, `embedding_experiment`. Only a few options of these are free: read the script's docstring first.
- Run the offline tests before any paid run. State the number of calls and the estimated cost first.
- Do not retry a failed paid call automatically.
- Tests must never reach a real service. Use fakes.

### Frozen evaluation data

- **Never edit or overwrite anything in `data/eval/`.** Every run writes a new file. `backend/tests/test_evidence.py` checks fingerprints.
- Never change questions, evidence, rubrics or pass rules after seeing a result. A missed rule stays recorded as missed.
- The field `recall_at_k` means Hit Rate@K. Keep the name in the data, and write "Hit Rate@K" in texts.
- Report numbers with their sample size. With 25 questions, one question is 4 points.

### Retrieval and generation

These belong together and were measured together. Changing one of them is a new experiment with its own approval:

- Corpus: five PDFs with the fingerprints in `corpus_manifest.py`. A new edition of a document needs a new index and a new evaluation.
- Chunks: structure-aware, at most 1,000 characters, 200 overlap, 2,922 chunks in the namespace `structured-v1`.
- Embeddings: `openai/text-embedding-3-small`, 1,536 dimensions. Queries and documents must use the same model.
- BM25 `k1=1.2`, `b=0.75`; 20 candidates per method; RRF `k=60`; reranker `bge-reranker-v2-m3`; 5 passages.
- Answers: `google/gemini-3.1-flash-lite`, temperature 0, at most 600 tokens, no retry, no other model as fallback.
- The namespaces `baseline-v1`, `cleaned-v1` and `structured-v1` are frozen. Do not write to them, and do not re-index.
- The running application must never create an index.

### Security

- All limits are enforced on the server, **before** paid work. Failures are closed: no identity or no quota store means no answer.
- Client identity is decided only in `app/security/client_ip.py`. Never trust `X-Forwarded-For` or `True-Client-IP` directly, and never fall back to the proxy address. `CLIENT_IP_HEADER` is safe only on a host that guarantees it. See the [incident report](docs/security/CLIENT_IDENTITY_INCIDENT.md).
- Do not weaken the production startup checks, the Content Security Policy or the request guard to make something work.
- Retrieved text and questions are untrusted data. Rules belong in the system message only, and the model gets no tools.
- The frontend shows model output as text, never as HTML. Citation details come from the index, never from the model.
- `NEXT_PUBLIC_*` values are public. Provider keys exist only in the backend environment.
- Every security fix needs a regression test.
- The query limit counts questions, not money. Do not describe it as a spending limit.

### Secrets and private files

- Never print, log or commit keys, `.env` files or connection URLs.
- The output of `docker compose config` and `docker inspect` contains the keys: do not share it.
- These stay out of Git: `.env*` (except the examples), `data/raw/*.pdf`, `docs/deployment/`, `CLAUDE.local.md`, `.claude/`, scan reports.
- The backend image contains the PDFs: keep it in a private registry.

## Conventions

- **Code:** simple over clever, small functions, type hints, no mutation of inputs. Reuse what exists before adding something.
- **Comments:** short, next to code that is not obvious, and about the reason. Write them for someone who is learning Python. Keep existing explanations when you edit.
- **Tests:** write the failing test first. Use names that describe the behaviour.
- **Dependencies:** add one only with a clear reason. Versions are exact: `requirements*.txt` name the packages, `constraints.txt` fixes all of them, and the frontend uses its lockfile. After a change, run `pip check`, `pip-audit` and `npm audit`. `orjson` must not come back.
- **Docker:** pin base images by digest. Build from a clean checkout, because files that exist only on your computer hide errors. Do not force-remove system packages to lower a scanner count.
- **Configuration:** every new setting goes into `Settings`, the matching `.env.example` and, if it matters in production, the README table.
- **Documents:** plain words, and only numbers that a file in this repository supports. Separate what was measured, what was observed once and what is assumed. Do not call the application "secure" or the answers "human-validated".
- **Git:** work on `main`, with small commits and a clear message. Never force-push or rewrite history. Commit, push, tag, upload or deploy only when the owner asks. CI must pass.

## Known limitations

- Exact control IDs are the weakest case: AC-2 ranks below its own enhancements, and IA-2(1) is not found.
- 12 chunks carry a wrong control ID (`AU-4`), taken from an example figure. This stays as measured.
- Answers can be worded differently between runs, because the models are hosted.
- `meteorjson` (needed by `langsmith`, not loaded by the application) is a temporary fork, maintained until 2027-05-31.
- Remaining container findings: [container security](docs/security/CONTAINER_SECURITY.md).

## Before you finish

1. Run the tests for what you changed, then the full suite.
2. Check `git diff` for secrets, private paths and unrelated changes.
3. Check that `data/eval/` is unchanged, unless you added a new result file.
4. Update the documents that your change makes wrong.
5. Say plainly what you did not test.
