# SecurityDocs AI — Frontend

The research workspace for **SecurityDocs AI**, a grounded cybersecurity standards
research assistant for querying NIST and CISA guidance with source-backed answers.

It is a single-page Next.js (App Router) application that talks to the existing
FastAPI backend. The browser calls **only** the FastAPI API; it never talks to
OpenRouter or Pinecone and never holds a secret.

```
Browser (Next.js page) ──HTTP/JSON──► FastAPI (/api/query, /api/quota, /api/corpus)
                                         └─► rate limiter ─► frozen RAG pipeline ─► Pinecone / OpenRouter
```

## Requirements

- Node.js 24 LTS (22.13 or newer in the 22 line also works)
- The SecurityDocs FastAPI backend running locally (see the [root README](../README.md))

## Installation

```bash
cd frontend
npm ci
```

`.npmrc` sets `legacy-peer-deps=true`: npm 11's peer resolver crashes on
Vitest's optional peers; the required peer (`vite`) is listed explicitly.

## Environment variables

Copy `.env.example` to `.env.local`:

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8000` | Base URL of the FastAPI backend |
| `ENABLE_HSTS` | blank | `true` adds the HSTS header; only for a site served over HTTPS |

Both are read at build time, so rebuild after changing them. Every `NEXT_PUBLIC_*` value is inlined into the JavaScript sent to browsers at
build time, so **never put an API key or any other secret here**.

## Development server

Start the backend first (from `../backend`, venv active):

```bash
uvicorn app.main:app --no-proxy-headers --port 8000
```

Then the frontend:

```bash
npm run dev          # http://localhost:3000
```

The backend only accepts browser requests from the origins in its
`CORS_ALLOWED_ORIGINS` setting (default: `http://localhost:3000` and
`http://127.0.0.1:3000`).

## Scripts and tests

```bash
npm run lint         # ESLint (Next.js core-web-vitals + TypeScript rules)
npm run typecheck    # generate the Next.js route types, then tsc --noEmit
npm test             # Vitest + React Testing Library (jsdom), all fetch() calls mocked
npm run build        # production build
npm start            # run that build with the standalone server (http://localhost:3000)
```

The build uses Next.js [standalone output](https://nextjs.org/docs/app/api-reference/config/next-config-js/output),
which `next start` does not support. `npm start` copies the static files into
`.next/standalone` and runs its `server.js`, as the Docker image does.

Tests never reach a real server: `vitest.setup.ts` replaces `fetch` with a
function that fails loudly, and each test installs its own fake backend.

`.github/workflows/ci.yml` runs all of these checks and the backend tests on every
pull request.

## Structure

```
src/
  app/layout.tsx, page.tsx, globals.css   root layout (Geist fonts), the page, design tokens
  components/
    ResearchWorkspace.tsx                 page state: question, request phase, quota, highlight
    Composer.tsx                          question box, example questions, quota indicator
    Answer.tsx                            answer renderer + citation chips, abstention, loading, errors
    Sources.tsx                           cited source cards, retrieved-evidence list
    InfoSections.tsx                      corpus (from /api/corpus) and methodology
    Chrome.tsx                            header and footer
  lib/
    api.ts                                typed API client (one request per question, no retries)
    answer.ts                             safe answer parser, abstention detection, page formatting
    quota.ts                              quota wording
    useReducedMotion.ts                   prefers-reduced-motion hook
```

## How the query limit works in the UI

The live demo allows **10 accepted queries per client IP per rolling 24 hours** (the backend's default is 5)
(a backend setting; every number on the page comes from the backend).
The limit is enforced by the **backend** (before any paid work); the frontend only
displays it:

- On load it reads `GET /api/quota` (which never consumes a query).
- After each query it reads the `RateLimit-Limit`, `RateLimit-Remaining` and
  `RateLimit-Reset` response headers (and the window from `RateLimit-Policy`).
- It reads `GET /api/quota` again when you return to the tab (at most every 10 seconds),
  when the reset time passes, and after an error that did not report the quota.
- On HTTP 429 it shows "Query limit reached", the reset time from the response,
  and disables the composer.
- Wording: "N of LIMIT queries remaining", "Resets in Xh Ym" (only when the backend
  reported a reset time), and "Public demo limit: LIMIT queries per rolling WINDOW."

If the frontend and the backend ever disagree, the backend wins. Example
questions only fill the composer; they never send a query by themselves.

## How citations work

The model writes temporary markers such as `[1]` or `[1, 3]` that refer to the
numbered evidence it was given. The backend validates them and returns
`citations` (only the sources actually cited) and `retrieved_evidence` (all five
passages given to the model) with **trusted metadata from the index**.

- Each marker becomes a small button; clicking it scrolls to, focuses and briefly
  highlights the matching source card (instant scrolling with reduced motion).
- Source cards show only backend fields: document title, pages, section,
  control ID/title/enhancement, CSF function/category. Nothing is invented.
- "Cited sources" and the collapsible "Retrieved evidence" are separate on
  purpose: a retrieved passage is not necessarily a supporting citation.

## Safety notes

- Model output is untrusted. `src/lib/answer.ts` recognises only paragraphs,
  lists, `**bold**` and citation markers; everything else is rendered as plain
  text by React. There is no `dangerouslySetInnerHTML`, no HTML rendering and no
  links created from model output.
- Error messages are fixed, friendly texts per category (422, 429, 500, 502,
  503, 504, network). Server error bodies are never displayed.
- One request at a time: the submit path is guarded against double clicks and
  repeated Enter presses, and expensive queries are never retried automatically.
