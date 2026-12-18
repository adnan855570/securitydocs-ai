# syntax=docker/dockerfile:1
# SecurityDocs AI backend (FastAPI) - production-style image (Step 15).
#
# Build context = backend/ (backend/.dockerignore keeps .env, .venv, tests,
# scripts and caches out). The five source PDFs live outside backend/ in
# data/raw and are passed as a second, NAMED build context called "corpus":
#   docker build --build-context corpus=../data/raw -t securitydocs-backend .
# (compose.yaml does this automatically.) The PDFs are needed at runtime: the
# BM25 index is rebuilt from them in memory at startup (app/retrieval/lexical.py).
# They are not in Git, so a hosting platform cannot build this image from the
# repository alone: build it locally and push it (docs/deployment/RENDER.md).

# Exact Python patch version + image digest: rebuilds always start from the
# same bytes (the tag alone can be re-pointed to a newer image).
FROM python:3.12.15-slim-bookworm@sha256:6a0e06f5ba0b373d051aabd3fffb9b873f27f9a2a3a14bcbe37dee6f0e3bbc70

# No .pyc files (the code directory is read-only for the app user anyway),
# unbuffered logs (appear immediately in `docker logs`), no pip cache/upgrade nag.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# lexical.py finds the PDFs at <repo root>/data/raw, i.e. three folders above
# app/retrieval/lexical.py. Mirroring the repository layout under /srv keeps
# that path working without any code change:
#   /srv/backend/app/retrieval/lexical.py  ->  /srv/data/raw/*.pdf
WORKDIR /srv/backend

# Dependencies first: this layer is cached until requirements.txt changes.
# requirements.txt holds runtime packages only (pytest/dev tools are in requirements-dev.txt).
# constraints.txt (-c) fixes the version of EVERY package, including the ones our
# packages pull in, to the versions the test suite ran with (Step 15A.1).
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

# A system user with no login shell and no home directory. The code below stays
# owned by root, so even a compromised process cannot modify the application.
RUN groupadd --system app && \
    useradd --system --gid app --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin app

COPY app ./app
COPY --from=corpus *.pdf /srv/data/raw/
# Stop the build if a PDF is missing or is not the document the search index was
# built from (SHA-256 check, Step 15A.1). Better here than after a deployment.
RUN python -c "from pathlib import Path; from app.ingestion.corpus_manifest import check_corpus; check_corpus(Path('/srv/data/raw'))"

USER app

# Documentation only: the port uvicorn listens on inside the container.
EXPOSE 8000

# Docker marks the container "healthy" once GET /health answers. uvicorn only
# starts answering after the startup warm-up (BM25 build + Pinecone connect,
# ~10-20 s), hence the generous start period. The slim image has no curl, so
# Python's standard library makes the request.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 0.0.0.0: listen on the container's network interface (127.0.0.1 would be
# unreachable from outside the container). --no-proxy-headers: never rewrite the
# client address from X-Forwarded-For (app/security/client_ip.py decides, using
# TRUSTED_PROXY_HOPS). --no-server-header: do not advertise "server: uvicorn".
# One worker: the in-memory rate limiter is per process (production needs Redis).
# No --reload and DEBUG stays false (default): this is the production server.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-server-header"]
