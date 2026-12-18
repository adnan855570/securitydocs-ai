# SecurityDocs AI — Backend

FastAPI service that answers questions from the indexed NIST/CISA documents. Setup, API keys, source PDFs and Docker are covered in the [root README](../README.md).

## Run

From this `backend/` directory, with the virtual environment active:

```bash
uvicorn app.main:app --no-proxy-headers --port 8000
```

| Route | Purpose |
|---|---|
| `POST /api/query` | Ask a question: `{"question": "..."}` (rate limited, makes paid calls) |
| `GET /api/quota` | Remaining questions for this client |
| `GET /api/corpus` | The indexed documents |
| `GET /health` | Health check |
| `GET /docs` | Interactive API docs (when `API_DOCS_ENABLED=true`) |

Every setting is described in `.env.example`.

## Tests

The suite is offline and makes no paid calls:

```bash
pip install -r requirements-dev.txt -c constraints.txt
python -m pytest -q
```

Tests that read the source PDFs are skipped when `data/raw/` is empty.

## Dependencies

`requirements.txt` lists what the app uses. `constraints.txt` fixes the exact version of every package, so local installs, CI and Docker match.

## Package layout

| Package | Purpose |
|---|---|
| `app/api/` | Query, quota and corpus routes |
| `app/core/` | Validated settings, readiness check and startup warm-up |
| `app/security/` | Rate limits, client IP, request guard, security headers |
| `app/ingestion/` | Source document checks, PDF loading, cleaning and chunking |
| `app/embeddings/`, `app/vectorstore/` | OpenRouter embeddings and Pinecone access |
| `app/retrieval/` | Dense, BM25, hybrid (RRF) and reranked retrieval |
| `app/generation/` | Grounded prompt, LLM call and citation validation |
| `app/evaluation/` | Retrieval and end-to-end evaluation |
| `scripts/` | Indexing, evaluation and inspection commands |
