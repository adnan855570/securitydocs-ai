# syntax=docker/dockerfile:1
# SecurityDocs AI frontend (Next.js) - production-style image (Step 15).
#
# Three stages: "deps" installs node_modules, "build" runs `next build`, and
# the final "runtime" stage copies ONLY the standalone server output. Compilers,
# dev dependencies (Vitest, ESLint, TypeScript) and source files never reach
# the image that runs.

# Node 24 LTS, exact version + digest so every rebuild starts from the same bytes.
# Build image: has npm and a shell. It never runs in production.
ARG NODE_IMAGE=node:24.24.0-trixie-slim@sha256:696012ce8fdf5dfaf5e4e65cfbfc0acb868dc62011226adcfb22e7f1b5e89cf7
# Runtime image (Step 15C.1): Google's "distroless" holds the same Node 24.24.0 on Debian 13
# and almost nothing else: no npm, shell, apt or Perl. Its tag names no exact version, so the
# digest matters: after changing it, check `docker run --rm <image> --version`.
ARG RUNTIME_IMAGE=gcr.io/distroless/nodejs24-debian13:nonroot@sha256:5fdb66b60fd1637afb585b529db7d4a3c58df77d6deecae93e6fb918844497fe

# --- Stage 1: install dependencies exactly as locked ---------------------------
FROM ${NODE_IMAGE} AS deps
WORKDIR /app
# .npmrc carries legacy-peer-deps (works around an npm 11 resolver crash).
COPY package.json package-lock.json .npmrc ./
# npm ci: install exactly package-lock.json, fail if it disagrees with package.json.
RUN npm ci --no-audit --no-fund

# --- Stage 2: production build -------------------------------------------------
FROM ${NODE_IMAGE} AS build
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
# NEXT_PUBLIC_* values are inlined into the JavaScript at BUILD time, so the
# API address is a build argument (public URL only: never put secrets here).
# ENABLE_HSTS is also read at build time (next.config.ts is serialized into
# the standalone server); leave it empty for local http.
ARG NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
ARG ENABLE_HSTS=
ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL} \
    ENABLE_HSTS=${ENABLE_HSTS} \
    NEXT_TELEMETRY_DISABLED=1
# public/ is optional and currently empty, and Git does not store empty folders. Create it
# if it is missing, so that the COPY in stage 3 also works in a fresh clone. Existing files stay.
RUN mkdir -p public && npm run build

# --- Stage 3: minimal runtime ---------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime
WORKDIR /app
# NODE_ENV=production: the strict CSP (no 'unsafe-eval') and production React.
# HOSTNAME=0.0.0.0: listen on the container's network interface.
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
# server.js + traced node_modules, then the static assets it serves itself.
# Files stay owned by root (read-only for the app user).
COPY --from=build /app/.next/standalone ./
COPY --from=build /app/.next/static ./.next/static
COPY --from=build /app/public ./public

# The unprivileged "nonroot" user of the distroless image (already its default; stated
# here so that it stays visible). As a number, a platform can verify it is not root.
USER 65532

# Documentation only: the port server.js listens on inside the container.
EXPOSE 3000

# Healthy once the page renders. There is no shell or curl, so node itself makes the request.
# It reads PORT, because a hosting platform may set another port than 3000.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/nodejs/bin/node", "-e", "fetch('http://127.0.0.1:' + process.env.PORT + '/').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"]

# The Next.js production server (never `next dev`). The image's entrypoint is already
# /nodejs/bin/node, so only the script name follows.
CMD ["server.js"]
