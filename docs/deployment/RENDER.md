# Deploying to Render

Status: **prepared, not deployed.** Nothing described here has been created. Render facts were checked against its documentation on 2026-12-18; check them again before you deploy.

## How the backend gets its five PDFs

The app rebuilds its keyword index from the original PDFs at startup, and they are not in Git. Render can therefore not build the backend from the GitHub repository alone. The recommended way is to **build the backend image on your own computer and let Render run it**:

1. Check your PDFs: `python -m scripts.fetch_corpus --check` in `backend/`.
2. Build the image for Render's platform, from the repository root:
   `docker build --platform linux/amd64 --build-context corpus=data/raw -t <registry>/<name>/securitydocs-backend:<version> backend`
3. Push it to a **private** registry, such as GitHub Container Registry, with `docker push`.
4. In Render, create the backend from an [existing image](https://render.com/docs/deploying-an-image) and add a registry credential. For GitHub's registry that is a token with only `read:packages`.

The build stops if a PDF is missing or differs from the original by even one byte: [`corpus_manifest.py`](../../backend/app/ingestion/corpus_manifest.py) holds the official URL and SHA-256 fingerprint of each file. The app repeats the check at startup.

Render does not redeploy by itself when you push a new image. Use a new version tag each time, then deploy it from the dashboard.

**Why Render does not download the PDFs itself:** this was tested. The four NIST files download and verify, but cisa.gov refuses scripts with a 403 error, so such a build could never finish.

**If a publisher replaces a document:** keep using your original. The Pinecone vectors were made from it, so a new revision needs a new, separately evaluated index. Do not just change the fingerprint.

**Rights:** NIST and CISA publish these documents for free public use. They are still kept out of Git and out of public images, so readers always get them from the publisher. Check each publisher's terms before you redistribute the files yourself.

## What you need

| Service | Render type | Settings |
|---|---|---|
| Backend | Web service from an existing image | Health check path `/health` |
| Frontend | Web service, Docker, from the GitHub repository | Root directory `frontend` |
| Rate-limit store | Key Value (Redis-compatible) | Same region as the backend, internal address only |

A free Key Value instance loses its data when it restarts, which resets every visitor's quota. Choose a plan with persistence if the limit must hold. Use the `noeviction` memory policy, so that quota records are never dropped silently.

Use **one** backend instance to start with. The app needs roughly 140 MB of memory when idle.

## Backend variables

| Variable | Value |
|---|---|
| `APP_ENV` | `production` (turns on the strict startup checks and HSTS) |
| `PORT` | `8000` (the port the image listens on; Render assumes 10000 otherwise) |
| `OPENROUTER_API_KEY`, `PINECONE_API_KEY` | Secret. Use separate keys for production |
| `PINECONE_INDEX` | Only if your index is not called `securitydocs-rag` |
| `RATE_LIMIT_STORE` | `redis` |
| `REDIS_URL` | Secret. The internal URL of the Key Value service |
| `CORS_ALLOWED_ORIGINS` | The exact frontend address, such as `https://your-frontend.example` (no slash at the end) |
| `TRUSTED_PROXY_HOPS` | See below |
| `API_DOCS_ENABLED` | `false` |
| `DEBUG` | `false` |
| `GLOBAL_DAILY_QUERY_LIMIT` | `300`, or lower: your cost ceiling per rolling 24 hours |

In production the app refuses to start if a key is missing, a setting is unsafe, a PDF is missing or altered, or the Pinecone index or its `structured-v1` namespace is missing or empty.

## Frontend variables

Render passes service variables to Docker as build arguments. Both values below are built into the frontend, so **rebuild it after changing them**. Never put a secret here.

| Variable | Value |
|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | The backend's public `https://` address, without a slash at the end |
| `ENABLE_HSTS` | `true` |

The Content Security Policy needs no extra setting: it allows the browser to contact the frontend itself and `NEXT_PUBLIC_API_BASE_URL`, and nothing else.

The two services need each other's address. Create both, note the addresses, set the variables, then deploy both again.

## Trusted proxy setting: test it, do not guess

`TRUSTED_PROXY_HOPS` says how many proxies in front of the app add an entry to the `X-Forwarded-For` header. Render's documentation does not state this number. A wrong value breaks the limit:

- **Too low:** all visitors share one quota of 5 questions.
- **Too high:** a visitor can fake an address and get around the limit.

Start with `1` and test it before you share the link. `/api/quota` is free to call:

1. From your network, ask one question in the app. `/api/quota` should now report 4 remaining.
2. Open `/api/quota` from another network, such as a phone on mobile data. It should report **5**. If it reports 4, the value is too low.
3. From your first network, run `curl -H "X-Forwarded-For: 203.0.113.7" https://<backend>/api/quota`. It should still report **4**. If it reports 5, the value is too high.

Repeat the test after changing the value or adding a custom domain.

## Health check

`/health` does no network or disk work and answers even when every worker is busy. It starts to answer only after the startup checks have finished, about 10 to 20 seconds after the container starts. Render gives each check 5 seconds, stops sending traffic after 15 seconds of failures and restarts the instance after 60 seconds.

`/health` does not notice if Pinecone or OpenRouter fails later. Watch the error rate of `/api/query` for that.

## Before going live

- [ ] Scan both images for known vulnerabilities. This has **not** been done: no offline scanner was available locally.
- [ ] Check the four open `orjson` advisories again (PYSEC-2026-4403, 4404, 4405 and 4406) and update as soon as a fixed release exists.
- [ ] Set spending limits and alerts at OpenRouter and Pinecone.
- [ ] Run the proxy test above.
- [ ] Ask one question on the live site, then check the browser console and the response headers.
- [ ] Work through section 25 of the [security audit](../security/STEP14_SECURITY_AUDIT.md), including request limits at the edge and log retention.
