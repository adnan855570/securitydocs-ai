# SecurityDocs AI

**Ask a question about NIST and CISA cybersecurity standards. Get an answer built only from the original documents, with the page it comes from.**

### [▶ Open the live demo](https://securitydocs-frontend.onrender.com)

[![CI](https://github.com/adnan855570/securitydocs-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/adnan855570/securitydocs-ai/actions/workflows/ci.yml)

![SecurityDocs AI start page with a question field, the remaining demo quota and four example questions](docs/screenshots/homepage.webp)

*The live application. The free demo allows 10 questions per network address in any 24 hours. After a quiet period the servers have to wake up first, so the first page load can take a while.*

## The problem

Security standards are long, dense and spread over many documents. NIST SP 800-53 alone defines more than a thousand controls and control enhancements.

- **Keyword search** finds a term such as `IR-4` on dozens of pages, but not the page that answers the question.
- **A general AI chatbot** answers fluently, but may invent a requirement, and gives no page to check.

SecurityDocs AI searches five standards, answers only from the passages it found, and links each statement to its document, section and page. If the passages do not support an answer, it is instructed to say so.

It is meant for people who need to look up and verify requirements: security engineers, compliance analysts, auditors and students. It does not replace the standards or professional advice.

## What it looks like

**An answer with citations.** Every statement carries a number. Clicking it jumps to the source.

![Answer to a question about control IR-4 with four cited requirements and the cited source, NIST SP 800-53 Rev. 5, page 179](docs/screenshots/grounded-answer.webp)

**The evidence behind it.** All five passages given to the model are listed, whether cited or not.

![Opened evidence panel listing five passages, one marked as cited and four as not cited](docs/screenshots/retrieved-evidence.webp)

<details>
<summary><b>More screenshots:</b> corpus, methodology and mobile layout</summary>

![Corpus section with the five NIST and CISA documents](docs/screenshots/corpus.webp)

*The five indexed documents.*

![Methodology section explaining retrieval, reranking, grounded answers and citations, with a short evaluation summary](docs/screenshots/methodology.webp)

*How an answer is made.*

<img src="docs/screenshots/mobile-responsive.webp" alt="The same answer on a phone-sized screen" width="320">

*The same answer on a phone-sized screen.*

</details>

All screenshots show the deployed application on 2026-12-19.

## Features

| Area | Implemented |
|---|---|
| **Retrieval** | Structure-aware chunks, semantic search, BM25 keyword search, Reciprocal Rank Fusion, cross-encoder reranking |
| **Answers** | Built from five retrieved passages, inline citations, page and section references, visible evidence, an explicit "not established" answer |
| **Safeguards** | Input validation, a quota per visitor, a question limit for everyone together, atomic counting in Redis |
| **Interface** | Responsive, keyboard-friendly, clear error and quota messages |
| **Engineering** | Frozen benchmarks, automated tests and CI, hardened containers, documented security review |

## Architecture

```mermaid
flowchart LR
    U["Browser"]
    subgraph Render["Hosting on Render"]
        F["Next.js frontend<br/>serves the page"]
        E["Cloudflare and Render<br/>HTTPS entry"]
        subgraph API["FastAPI backend"]
            V["Request checks"]
            Q["Quota and<br/>global limit"]
            H["Dense search + BM25<br/>merged with RRF"]
            K["Reranking<br/>20 to 5 passages"]
            G["Answer and<br/>citation check"]
        end
        R[("Redis")]
    end
    O["OpenRouter<br/>embeddings and LLM"]
    P[("Pinecone<br/>vectors and reranker")]

    U -->|"loads page"| F
    U -->|"asks question"| E
    E --> V --> Q --> H --> K --> G
    Q <--> R
    H <--> O
    H <--> P
    K <--> P
    G <--> O
    G -->|"answer, citations, evidence"| U
```

The browser calls the FastAPI backend directly. Next.js serves the page and is not a proxy for the API, so no provider key ever reaches the frontend.

## How it works

### Preparing the documents (once)

1. **Extract** the text of each PDF page with PyMuPDF, keeping file and page number.
2. **Clean** it: remove running headers, page numbers and tables of contents.
3. **Split** it along the structure of the documents: controls, enhancements, CSF categories, sections. Each chunk keeps its heading, page range and control ID.
4. **Embed** the 2,922 chunks with `text-embedding-3-small` (1,536 dimensions) and store them in Pinecone.

The BM25 index is not stored. The backend builds it from the same PDFs in memory at startup.

### Answering a question

1. **Check** the request and count it against the quota, before any paid call.
2. **Search** twice: by meaning in Pinecone and by exact terms with BM25, 20 results each.
3. **Merge** both lists with Reciprocal Rank Fusion.
4. **Rerank** the best 20 with a cross-encoder and keep 5.
5. **Answer** with `gemini-3.1-flash-lite`, using only these 5 numbered passages.
6. **Check the citations:** numbers that were never supplied are removed. Titles and pages come from the index, never from the model.

| Technique | Why it is there |
|---|---|
| Structure-aware chunks | Plain splitting separated headings such as "IA-2" from the requirement below them |
| BM25 next to embeddings | Embeddings handle paraphrases well and exact IDs poorly. BM25 is the opposite |
| Rank fusion | The two scores are on different scales, so only the ranks are combined |
| Reranking | The right passage was often found, but too far down the list |
| Abstention | In this field, a missing answer is better than an invented one |

## Documents

| Document | Publisher | Official source |
|---|---|---|
| Cybersecurity Framework (CSF) 2.0 | NIST | [NIST.CSWP.29](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) |
| SP 800-53 Rev. 5, Security and Privacy Controls | NIST | [NIST.SP.800-53r5](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf) |
| SP 800-61 Rev. 3, Incident Response | NIST | [NIST.SP.800-61r3](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf) |
| SP 800-63B-4, Authentication and Authenticator Management | NIST | [NIST.SP.800-63B-4](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63B-4.pdf) |
| Zero Trust Maturity Model 2.0 | CISA | [cisa.gov](https://www.cisa.gov/sites/default/files/2023-04/CISA_Zero_Trust_Maturity_Model_Version_2_508c.pdf) |

Together they have 733 pages with text, 725 after cleaning. The PDFs are not in this repository. A script downloads them from the publishers and checks each file against a stored SHA-256 fingerprint. The backend repeats the check at startup, because page references are only right for exactly these files.

Page numbers count the pages of the PDF file. They can differ from the number printed on the page.

## Evaluation

### Retrieval

Each stage was measured on the same 25 questions, changing one thing at a time.

| Stage | Hit Rate@1 | Hit Rate@5 | Hit Rate@10 | MRR@10 |
|---|---|---|---|---|
| Dense baseline | 0.32 | 0.68 | 0.76 | 0.461 |
| + Cleaned text | 0.36 | 0.68 | 0.88 | 0.523 |
| + Structure-aware chunks | 0.48 | 0.84 | 0.88 | 0.617 |
| BM25 only, for comparison | 0.40 | 0.84 | 0.88 | 0.594 |
| Dense + BM25 with RRF | 0.56 | 0.80 | 0.92 | 0.683 |
| **+ Reranking (final)** | **0.76** | **0.92** | **0.96** | **0.814** |

*Hit Rate@K* is the share of questions with at least one relevant passage in the first K results. The result files use the older label "Recall@K" for the same number.

Not every step helped everywhere. Reranking improved nine questions and made four worse, mostly exact control IDs. The [experiment report](docs/evaluation/RETRIEVAL_EXPERIMENTS.md) covers what failed and why.

### Answers

One run with 25 answerable questions and 5 questions the documents cannot answer:

| Measure | Result |
|---|---|
| Correct answers | 20 of 25 (80%) |
| Partially correct / incorrect / declined | 3 / 1 / 1 |
| Statements fully supported by the evidence | 111 of 115 (96.5%) |
| Citation numbers that exist | 78 of 78 |
| Citations that fully support their statement | 119 of 155 (76.8%), another 34 partly |
| Unanswerable questions correctly declined | 5 of 5 |

**How to read this:** the scoring rules and expected facts were fixed before the run. An AI assistant reviewed the answers against them, and the author decided two borderline cases. There was no independent human review. With 25 questions, one question changes a result by 4 points. All five answers that were not fully correct missed a passage that never reached the model.

The [evaluation report](data/eval/generation/STEP12_EVALUATION_REPORT.md) lists every question and failure.

## Performance

| Median, measured in October 2026 | Before | After |
|---|---|---|
| Retrieval, including reranking | 8.1 s | 2.2 s |
| First question after a start | 22.2 s | 5.6 s |

Reusing connections and building the BM25 index at startup made the difference. The rankings stayed identical for all 30 test questions. Writing the answer took a median of 2.5 s in the evaluation run.

Two live questions on 2026-12-19 took 2.8 s and 3.2 s. These are single observations, not an average. A sleeping server adds its own start time.

The frontend image shrank from 413 to 298 MB by moving to a minimal base image without a shell or npm.

## Security

**What the design protects against:** strangers spending the API budget, forged identities, hostile websites using a visitor's browser, instructions hidden in questions or documents, and leaked keys. There are no accounts and no private documents.

| Control | Detail |
|---|---|
| **Input** | 1,000 characters per question, 16 KB per request, JSON only, unknown origins refused |
| **Limits** | Per visitor and for everyone together, counted atomically in Redis before paid work. They count questions, not money: spending limits are set at the providers |
| **Identity** | One documented header from the hosting platform. If it is missing or ambiguous, the question is refused |
| **Prompt injection** | Rules and evidence are kept apart, evidence is marked as untrusted, the model has no tools, output is shown as plain text |
| **Browser** | Strict Content Security Policy with a new nonce per request, HSTS, no framing |
| **Containers** | Non-root users, base images pinned by digest, no setuid programs |
| **Startup** | Production refuses to start with unsafe settings, missing keys or altered documents |

These measures lower the risk. They do not make the application fully secure, and prompt injection has no complete defence.

**Known open points:** the last scan of the backend image shows 2 critical and 3 high findings without a Debian fix. No reachable path was found by reviewing them, and no exploit was attempted.

**A real incident:** after the first deployment, one visitor could receive two different quotas. The [incident report](docs/security/CLIENT_IDENTITY_INCIDENT.md) explains the investigation, a wrong first assumption and the fix.

## Technology

| Area | Used here | Why |
|---|---|---|
| **Frontend** | Next.js 16.4.6, React 19.3.0, TypeScript 5, Tailwind CSS 4 | Server rendering allows a strict security policy per request |
| **Backend** | Python 3.12, FastAPI 0.141.1, Pydantic 2.11.4 | Typed requests and settings, validated in one place |
| **Documents** | PyMuPDF 1.28.2, LangChain text splitters 1.1.3 | Reliable page text. LangChain is used only for splitting |
| **Embeddings** | OpenAI `text-embedding-3-small` through OpenRouter | Low cost and good enough to compare retrieval methods |
| **Vector database** | Pinecone, SDK 11.1.0 | Managed, with separate namespaces for each experiment |
| **Keyword search** | Own BM25, no extra package | Small corpus, and control IDs need their own tokenizer |
| **Reranking** | `bge-reranker-v2-m3`, hosted by Pinecone | Open model without gigabytes of local dependencies |
| **Answers** | Google `gemini-3.1-flash-lite` through OpenRouter | Cheap and fast. Finding the evidence is the hard part |
| **Quota** | Redis with a Lua script | Parallel requests cannot pass the limit |
| **Quality** | pytest, Vitest, ESLint, pip-audit, Bandit, detect-secrets | Offline tests without paid calls |
| **Delivery** | Docker, GitHub Actions, GitHub Container Registry, Render | Repeatable builds. The backend image stays private |

## Run it yourself

**You need** Python 3.12, Node.js 24, and API keys for [OpenRouter](https://openrouter.ai/keys) and [Pinecone](https://app.pinecone.io). Tests need no keys.

### 1. Backend

Windows PowerShell:

```powershell
git clone https://github.com/adnan855570/securitydocs-ai.git
cd securitydocs-ai\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -c constraints.txt
Copy-Item .env.example .env
python -m scripts.fetch_corpus
```

macOS or Linux:

```bash
git clone https://github.com/adnan855570/securitydocs-ai.git
cd securitydocs-ai/backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints.txt
cp .env.example .env
python -m scripts.fetch_corpus
```

The last command downloads and checks the PDFs. CISA's website refuses scripts, so it prints that link for your browser. Save the file as described and run the command again.

Enter `OPENROUTER_API_KEY` and `PINECONE_API_KEY` in `backend/.env`.

**Build the search index once.** This creates a Pinecone index and makes paid embedding calls, about 510,000 tokens or one US cent when it was measured. The application never does this on its own:

```bash
python -m scripts.index_corpus --clean --chunker structured --namespace structured-v1
```

Start the API at http://127.0.0.1:8000. Every question you ask costs a small amount at both providers.

```bash
uvicorn app.main:app --no-proxy-headers --port 8000
```

### 2. Frontend

In a second terminal, from the repository folder:

```powershell
cd frontend
npm ci
Copy-Item .env.example .env.local
npm run dev
```

On macOS or Linux use `cp` instead of `Copy-Item`. Open http://localhost:3000. For a production build, use `npm run build` and then `npm start`.

### Or with Docker

After the backend steps above (PDFs, `backend/.env` and index), from the repository folder:

```bash
docker compose up --build
```

Open http://localhost:3000. Stop with `docker compose down`. If a port is busy, set `FRONTEND_PORT` or `BACKEND_PORT` first. `compose.yaml` is for local use only. The backend image contains the PDFs, so keep it private.

### Configuration

Local use needs only the two keys. Every setting is explained in [`backend/.env.example`](backend/.env.example) and [`frontend/.env.example`](frontend/.env.example). A public deployment needs these changes:

| Variable | Local | Production |
|---|---|---|
| `APP_ENV` | `development` | `production` |
| `RATE_LIMIT_STORE`, `REDIS_URL` | `memory`, blank | `redis` and its address (secret) |
| `RATE_LIMIT_MAX_REQUESTS` | `5` | Questions per visitor. The live demo uses 10 |
| `GLOBAL_DAILY_QUERY_LIMIT` | `300` | Questions of all visitors together in 24 hours |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,...` | The exact `https://` address of the frontend |
| `CLIENT_IP_HEADER` | blank | `cf-connecting-ip`, only on Render or a host with the same guarantee |
| `TRUSTED_PROXY_HOPS` | `0` | `0` together with `CLIENT_IP_HEADER` |
| `API_DOCS_ENABLED` | `true` | `false` |
| `NEXT_PUBLIC_API_BASE_URL` (frontend) | `http://127.0.0.1:8000` | The `https://` address of the backend |
| `ENABLE_HSTS` (frontend) | blank | `true` |

Set secrets in the hosting platform, never in a file. The two frontend values are read during the build, so rebuild after changing them. Before you set `CLIENT_IP_HEADER`, read [when it can be trusted](docs/security/CONTAINER_SECURITY.md#why-the-header-can-be-trusted-here-and-only-here).

## Tests and CI

```bash
# backend/
pip install -r requirements-dev.txt -c constraints.txt
python -m pytest -q

# frontend/
npm run lint
npm run typecheck
npm test
npm run build
```

| Suite | With the PDFs | In CI, without PDFs |
|---|---|---|
| Backend | 741 passed | 738 passed, 3 skipped |
| Frontend | 88 passed | 88 passed |

The three skipped tests read the PDFs. All tests run offline and replace the paid services with fakes. [GitHub Actions](.github/workflows/ci.yml) runs both suites on every push, checks that the frozen evaluation files are unchanged, and builds the frontend image from a clean checkout. It needs no secrets and deploys nothing.

## Deployment

| Part | Runs as |
|---|---|
| Frontend | Render web service, built from this repository |
| Backend | Render web service, running image 1.0.2 from a private registry |
| Quota | Redis-compatible store on the private network |
| Search and models | Pinecone and OpenRouter |

The backend image is built and tested locally, because it needs the PDFs, which are not in Git.

## Project structure

```text
securitydocs-ai/
├── backend/
│   ├── app/
│   │   ├── api/            routes for questions, quota and corpus
│   │   ├── core/           settings, readiness check, warm-up
│   │   ├── ingestion/      PDF loading, cleaning, chunking
│   │   ├── embeddings/     OpenRouter embeddings
│   │   ├── vectorstore/    Pinecone access
│   │   ├── retrieval/      dense, BM25, fusion, reranking
│   │   ├── generation/     prompt, model call, citation check
│   │   ├── security/       quota, client identity, request checks
│   │   └── evaluation/     metrics and benchmark runners
│   ├── scripts/            indexing, evaluation, inspection
│   └── tests/
├── frontend/src/           Next.js app, components, API client
├── data/eval/              frozen questions, evidence and results
├── docs/                   evaluation, security, screenshots
├── .github/workflows/      CI
└── compose.yaml            local Docker setup
```

## Limitations

- **Scope:** five documents, English text only. Content inside figures is not read.
- **Exact control IDs are the weakest case.** A question about AC-2 finds its enhancements before the control itself, and IA-2(1) is not found at all.
- **Small benchmark:** 25 + 5 questions, one run, no independent reviewer.
- **Citations can be too broad:** about one in five supports its statement only partly.
- **Hosted models change.** The same question can get a differently worded answer.
- **Quotas count network addresses, not people.** Colleagues behind one address share a quota.
- **Dependencies:** the demo needs Render, OpenRouter and Pinecone to be available, and it trusts the platform's network.

**Ideas, not implemented:** lighter chunk headings to fix the control ID problem, filters by document, a larger and independently reviewed benchmark, query rewriting.

## Documentation

- [Retrieval experiments](docs/evaluation/RETRIEVAL_EXPERIMENTS.md): what was tried, what helped, what failed
- [Answer evaluation](data/eval/generation/STEP12_EVALUATION_REPORT.md): every question, score and failure
- [Security audit](docs/security/STEP14_SECURITY_AUDIT.md): threat model, findings and fixes
- [Container security](docs/security/CONTAINER_SECURITY.md): scans and remaining findings
- [Incident report](docs/security/CLIENT_IDENTITY_INCIDENT.md): the unstable quota in production
- [Backend](backend/README.md) and [frontend](frontend/README.md) notes for developers
- [CLAUDE.md](CLAUDE.md): rules for AI coding assistants in this repository

## About

Developed by **Adnan Khan** as a portfolio project in practical AI engineering: retrieval, evaluation, security and running a system in production. AI coding assistants were used during development.

No licence has been chosen yet. The code is public to read, but no permission for reuse is granted so far. The NIST and CISA documents belong to their publishers.

*Always check the cited source before relying on an answer.*
