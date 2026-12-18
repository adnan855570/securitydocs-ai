# SecurityDocs AI

SecurityDocs AI is a production-oriented retrieval-augmented generation (RAG) assistant for cybersecurity standards. Ask a question about public NIST and CISA guidance and get a grounded answer with the supporting evidence and citations.

## Project Overview

Security standards are long, dense and spread across many documents, so finding the exact requirement is slow. SecurityDocs AI searches five of them (NIST CSF 2.0, SP 800-53 Rev. 5, SP 800-61 Rev. 3, SP 800-63B-4 and the CISA Zero Trust Maturity Model v2) and answers only from the passages it retrieves. Each citation points to its source document, pages and control or section. When the retrieved evidence does not support an answer, the assistant is instructed to say so instead of guessing.

## Tech Stack

| Area | Technologies |
|---|---|
| **Frontend** | Next.js, React, TypeScript, Tailwind CSS |
| **Backend** | Python, FastAPI, Pydantic, PyMuPDF, LangChain text splitters (splitting only) |
| **Retrieval** | Pinecone (vector search), BM25, Reciprocal Rank Fusion, `bge-reranker-v2-m3` |
| **Models** | OpenRouter: `text-embedding-3-small` (embeddings), `gemini-3.1-flash-lite` (answers) |
| **Testing / Infrastructure** | Docker, pytest, Vitest, pip-audit, Bandit, detect-secrets |

## RAG Architecture

```text
User Question
      ↓
Query Embedding
      ↓
Dense Retrieval (top 20) + BM25 (top 20)
      ↓
Reciprocal Rank Fusion
      ↓
Cross-Encoder Reranking
      ↓
Top 5 Evidence Passages
      ↓
Grounded LLM Generation
      ↓
Answer + Validated Citations
```

- **Structure-aware chunking** keeps control and section headings with their text.
- **Hybrid retrieval** combines dense semantic search with BM25 keyword search, then reranks the fused results.
- **Citation validation** removes any source number the model was not given; citation details come from the index, not the model.
- **Abstention** is the expected answer when the evidence is insufficient.

## Experiment

Each stage was measured on the same 25 verified questions, changing one variable at a time.

| Stage | Hit Rate@5 | Hit Rate@10 | MRR@10 |
|---|---|---|---|
| Dense baseline | 0.68 | 0.76 | 0.461 |
| + Cleaned corpus | 0.68 | 0.88 | 0.523 |
| + Structure-aware chunking | 0.84 | 0.88 | 0.617 |
| + Hybrid retrieval (BM25 + RRF) | 0.80 | 0.92 | 0.683 |
| **+ Reranking (final)** | **0.92** | **0.96** | **0.814** |

Hit Rate@K is the share of questions with at least one relevant passage in the top K. The evaluation files in this repository use its historical label, "Recall@K". The final architecture was selected on measured retrieval performance.

## Final Evaluation

One end-to-end run on 25 answerable and 5 unsupported questions. Answers were scored against rubrics established before the evaluation and reviewed by an AI assistant, with two borderline cases decided by the project author:

- **80%** of answers fully correct (20/25)
- **96.5%** claim-level faithfulness (111/115 claims fully supported by the evidence)
- **99.1%** citation completeness (111/112)
- **5/5** unsupported questions correctly refused

The [evaluation report](data/eval/generation/STEP12_EVALUATION_REPORT.md) covers the method, the weaker results and the failure analysis.

## Run Locally

**You need:**

- Python 3.12
- Node.js 24 LTS (22.13 or newer in the 22 line also works)
- An [OpenRouter](https://openrouter.ai/keys) API key and a [Pinecone](https://app.pinecone.io) API key

### Backend

Windows PowerShell:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -c constraints.txt
cp .env.example .env
python -m scripts.fetch_corpus
```

On macOS/Linux, create and activate the environment with `python3.12 -m venv .venv` and `source .venv/bin/activate`. The last command downloads the source PDFs and verifies their checksums. CISA's site refuses scripts, so it prints that link for you to open in a browser; run the command again afterwards.

Set `OPENROUTER_API_KEY` and `PINECONE_API_KEY` in `backend/.env`. With a new Pinecone account, build the index once (this makes paid embedding calls):

```powershell
python -m scripts.index_corpus --clean --chunker structured --namespace structured-v1
```

Start the API at http://127.0.0.1:8000 (startup takes about 15 seconds):

```powershell
uvicorn app.main:app --no-proxy-headers --port 8000
```

### Frontend

In a second terminal:

```powershell
cd frontend
npm ci
cp .env.example .env.local
npm run dev
```

Open http://localhost:3000.

## Run with Docker

Docker uses the same `backend/.env`, PDFs and Pinecone index as above. From the repository root:

```bash
docker compose up --build
```

Open http://localhost:3000. If port 3000 or 8000 is busy, set `FRONTEND_PORT` and `BACKEND_PORT` first. Stop with `docker compose down`.

## Demo

> Demo video coming soon.

## Security

The application completed a dedicated security audit covering the API, frontend, AI-specific risks, dependencies and secrets. See [docs/security/STEP14_SECURITY_AUDIT.md](docs/security/STEP14_SECURITY_AUDIT.md).

## Limitations

- Answers depend on the retrieved passages. If the right passage is not found, an answer can be incomplete or declined.
- Answers come from a hosted language model, so wording and completeness can vary between runs. The scores above describe one run.
- Always check the cited source before relying on an answer.

## Project Status

- [x] RAG implementation and evaluation
- [x] Frontend
- [x] Security audit
- [x] Docker validation
- [ ] Render deployment ([prepared](docs/deployment/RENDER.md), not deployed)
