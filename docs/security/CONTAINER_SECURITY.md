# Container security (Steps 15C.1 and 15D.1)

Checked on 2026-12-19. Backend 1.0.2 and the frontend run on Render. Vulnerability data changes daily: scan again before every release.

| Image | Base at runtime | User |
|---|---|---|
| Backend `ghcr.io/adnan855570/securitydocs-backend:1.0.2` | `python:3.12.16-slim-trixie` (Debian 13) | `app` (uid 999) |
| Frontend `securitydocs-frontend:1.0.1` | `gcr.io/distroless/nodejs24-debian13:nonroot` (Node 24.24.0) | `nonroot` (uid 65532) |

Every base image is pinned by SHA-256 digest in the Dockerfiles. These exact local images were both scanned and tested:

| Image | ID | Size |
|---|---|---|
| Backend 1.0.2 | `sha256:e5a077991b633660f0c0e01555be0972ab74320cedb553f846cd0171d35180b5` | 448 MB |
| Backend 1.0.1 (used for the retrieval regression below) | `sha256:5c15fd8677a31098b66a3bf2a64872d01a3ce5e3fdc3d5814da3e3dd66d768c3` | 448 MB |
| Frontend | `sha256:aa0c3a955a08296cfcf766e9d913cb1479954d0456bc791ee7d60b38dfd9ee31` | 298 MB |

## Docker Scout: before and after

| Image | | Critical | High | Medium | Low | Unspecified | Total |
|---|---|---|---|---|---|---|---|
| Backend | before | 3 | 32 | 51 | 59 | 2 | 147 |
| Backend | **after** | **2** | **3** | 7 | 27 | 1 | 40 |
| Frontend | before | 2 | 40 | 30 | 46 | 0 | 118 |
| Frontend | **after** | **0** | **0** | 0 | 8 | 0 | 8 |

"After" is backend 1.0.1. Backend 1.0.2 has the same packages and exactly the same findings: only three application files changed.

## What changed

- **Debian 12 to Debian 13.** Debian 12 had no fix for most of the findings, so installing its updates would not have helped. Python 3.12 and Node 24 stay the same release lines.
- **Distroless frontend.** The image has no npm, shell, package manager or Perl. All 28 high findings in `tar`, `undici` and `brace-expansion` were inside npm, which the running site never used.
- **orjson removed.** It has a critical flaw without a fixed release (CVE-2026-120506) and a high one (CVE-2026-111182). See below.
- **Setuid bits cleared in the backend image.** Programs such as `mount` and `su` can no longer run as root when the app user starts them.
- **pip removed from the backend image.** The running API never installs packages.

## orjson, Pinecone and meteorjson

orjson came in through two packages. `pinecone` 11.1.0 dropped it because of these flaws. `langsmith` (needed by `langchain-core`) replaced it with `meteorjson`, a fork by Trail of Bits, from version 0.16.11 on.

A different name does not make a fork safe, so `meteorjson` 3.13.0 was checked separately:

- **Origin:** PyPI's attestation ties it to the `trailofbits/meteorjson` repository. `pinecone` and `langsmith` have the same kind of proof for their official repositories.
- **Fixes for the orjson flaws:** commits `e2e1324b` (writes past the buffer), `12458e50` (colliding object keys) and `20b2e23b` (released memoryviews).
- **It has three open medium advisories of its own**, all affecting 3.13.0 without a fix: GHSA-qqhf-38q8-r27p, GHSA-qrww-563p-hxwh and GHSA-42ff-wvjr-wm4m. They need an application that serialises dataclasses, time zones or NumPy arrays with it. Ours does not: neither `langsmith` nor `meteorjson` is loaded by the running server.
- **It is temporary.** Trail of Bits maintains it until 2027-05-31. Look for a newer `langsmith` before then.

### Pinecone 10.0.0 to 11.1.0

This is a major version, one day old when tested, and it uses Pinecone API version `2026-10` instead of `2026-07`.

| Check | Result |
|---|---|
| HTTP requests for describe, search, stats and rerank (local fake server) | Same paths and JSON content. Only the version headers and the key order in the search body differ |
| Live search with 4 stored vectors, top 20 each | Same 80 results: IDs, order, text, metadata and scores (largest difference 0.0) |
| Vector counts | 3,246 / 2,645 / 2,922, unchanged |
| Cost of the live check | 15 read units, no writes, no AI calls |
| Live 30-question regression, including reranking | 29 of 30 identical, see below |

### Retrieval regression with Pinecone 11.1.0

Run once on 2026-12-19, inside the scanned backend image, against the frozen rankings. Result file: [`step15c1_retrieval_regression.json`](../../data/eval/latency/step15c1_retrieval_regression.json).

| | Frozen | Pinecone 11.1.0 |
|---|---|---|
| Hit@1 / @3 / @5 / @10 (25 scored questions) | 0.76 / 0.88 / 0.92 / 0.96 | the same |
| MRR@10 | 0.814 | the same |
| Top-5 and top-20 identical | | **29 of 30** (all 25 scored questions, including the 6 about the CSF) |

**The pass rule set before the run was 30 of 30, so it was not met. The result stays 29 of 30.** It was accepted as a documented exception after the controlled comparison below. The two differences:

1. **`unsup-005`** ("maximum fine under the EU GDPR", which the documents do not answer). One of the 20 candidates was replaced by another at the edge of the list (position 19 or 20). The new one was then ranked 5th, so the model would see one different passage. All scores are close to zero (0.0013 or less): no passage is relevant in either run.
2. **`eval-009`** (control IA-2). The order is identical, but 2 of 20 reranker scores moved by at most 0.003.

### Controlled comparison of both Pinecone clients

Two normal runs differ in two ways: the client, and the question embedding, which is never exactly the same twice. This experiment separates them. Both questions were embedded three times, and each saved vector went through client 10.0.0 (in image 1.0.0) and 11.1.0 (in image 1.0.1). Result file, including all vectors: [`step15c1_sdk_comparison.json`](../../data/eval/latency/step15c1_sdk_comparison.json).

| Stage, for all 6 pairs | Same chunks and order | Largest score difference |
|---|---|---|
| Request content for search and reranking | yes (only the API version and JSON key order differ) | - |
| Vector search, 20 candidates | yes | 0.0 |
| Keyword search and merged candidates | yes | 0.0 |
| Final top 5 and top 20 after reranking | yes | 0.0 |

**Passed.** For these inputs the two clients give exactly the same results, at the candidate stage and at the reranking stage. It used 6 embeddings, 12 searches and 12 reranks.

What this says about the original difference:

- **Confirmed: the client upgrade did not cause it.** The *old* client now also returns the new `unsup-005` ranking and the new `eval-009` scores, for every embedding.
- **Confirmed: `unsup-005` starts at candidate selection.** Only vector search finds the two swapped passages. They are almost tied: 0.00003 to 0.00012 apart, while one passage's score moves by up to 0.00015 between embeddings of the same question. Every passage present in both runs kept its reranker score.
- **Not explained: why the October run had the other order.** Embedding variation is large enough to swap them, but none of the three new embeddings did. A change at the embedding provider or at Pinecone since October is also possible. The October embeddings were not stored.
- **Not explained: the two `eval-009` scores.** The merged candidates now reach the reranker in a slightly different order, which may affect its arithmetic. This was not tested.

**Latency of the 30-question run** (median): embedding 734 ms, vector search 263 ms, reranking 496 ms (Step 13: 1,318, 329 and 533 ms). The 95th percentile of reranking was higher, 1,101 ms against 866 ms. Questions, day and environment differ, so this shows no slowdown but does not prove a speed-up.

## Remaining critical and high findings

Scout's list is not complete: it leaves out issues that Debian has triaged as minor. Every installed Debian package was therefore also checked against the [Debian security tracker](https://security-tracker.debian.org/), with scores from CVE.org. **None of the findings below has a fix in Debian 13 yet.** "Scout" marks those that Scout reports too.

### Backend

| Finding | Severity | Can it be reached? |
|---|---|---|
| Perl CVE-2026-151128, CVE-2026-151129 (Scout) | Critical | **No, the flawed code is not in the image.** It is in `Module::Load`, which Debian ships in a separate package. Scout matches the source package name |
| Perl CVE-2026-148636 (Scout), CVE-2026-82560, CVE-2026-9538 | High | **No, not in the image** (`CPAN::Meta::YAML`, `Pod::Text`, `Archive::Tar`) |
| SQLite CVE-2026-154739, CVE-2026-154740 (Scout), CVE-2026-119373, CVE-2026-119374, CVE-2026-119379, CVE-2026-119586, CVE-2025-70873 | High | No. They need attacker-written SQL or a crafted database, change set or ZIP file. The server does not load SQLite, and has no SQL or file input |
| ncurses CVE-2025-69720 | Critical (9.8) | No. Flaw in the `infocmp` command, which nothing runs |
| util-linux CVE-2026-76642, -78408, -78409, -78410 | High | No. They need a local user and a privileged `mount` or `nsenter`. Setuid bits are cleared and the app is not root |
| acl CVE-2026-54369, -54370; attr CVE-2026-54371; coreutils CVE-2017-18018; pam CVE-2026-137898 | High | No. Local attacks on file tools or logins run by a privileged user. Nothing here runs them |

### Both images

| Finding | Severity | Can it be reached? |
|---|---|---|
| glibc CVE-2026-146837 | High | No. The attacker must control the `LANG` variable, which the image or platform sets |
| glibc CVE-2026-146838 | High | No. Only affects the CP1255 character set; the apps use UTF-8 |
| libstdc++ CVE-2026-95619, CVE-2026-102010 | High | No known path. They need very large aligned allocations or one rarely used C++ function. Request size is capped at 16 KiB in the backend. Not proven for every native library |

Debian also keeps a few old, disputed issues open as "unimportant" without a score, mostly in glibc.

### Why Perl and SQLite are still in the backend image

`perl-base` is marked essential by Debian, and Debian's own `util-linux` needs SQLite (through `liblastlog2`). Forcing them out would lower the scanner count and leave broken packages behind. The risk is documented instead.

### How certain is each statement?

| Kind | What it covers |
|---|---|
| **Confirmed in the final images** | The flawed Perl modules are absent. No setuid programs. orjson and pip are absent. The app process loads neither SQLite, `langsmith` nor `meteorjson`. The users are not root. No shell or npm in the frontend |
| **Conclusion from reading advisories and code** | SQLite, ncurses, util-linux, acl, attr, coreutils, pam, glibc: the input or command each attack needs does not exist in this app |
| **Assumption** | Nobody else can run commands in the container or change its environment variables. No native library triggers the two libstdc++ flaws |

### Residual risk

- No exploit was attempted for any of these findings.
- An attacker who can already run code in the backend container would find a shell and system tools there. The non-root user, cleared setuid bits and read-only code limit what they could do.
- Libraries compiled into Next.js have no version number in the scan, so Scout cannot check them. `npm audit` covers Next.js itself and reports 0 vulnerabilities.

## Which protections also apply on Render?

| Protection | Where it comes from | On Render |
|---|---|---|
| Non-root user, code owned by root, no setuid programs, no npm or shell in the frontend | The images | Yes, they are part of the image |
| Request size limit, origin check, rate limits, security headers, strict production checks | The application | Yes, with the production values in the [README](../../README.md#configuration) |
| Read-only filesystem, all capabilities dropped, `no-new-privileges`, ports on 127.0.0.1 only | `compose.yaml` | **No.** Render does not read this file, and no equivalent setting was found in its documentation |
| Docker `HEALTHCHECK` | The images | Do not rely on it: set Render's own HTTP health check |

Render states that its services [run in unprivileged containers](https://render.com/blog/host-a-dev-environment-on-render-with-vs-code-and-tailscale). What exactly that restricts is not specified, so treat the third row as missing there.

## Client identity on Render

The question quota counts per visitor address. In production with backend 1.0.1, one visitor had more than one quota. Severity: medium. Backend 1.0.2 fixes this and runs in production since 2026-12-19. The investigation and the production tests are in the [incident report](CLIENT_IDENTITY_INCIDENT.md).

### What is known

| Kind | Statement |
|---|---|
| **Confirmed** | Identical `GET /api/quota` requests, without any forged header and on one connection, returned two different quotas at random (24 requests) |
| **Confirmed** | Fake `X-Forwarded-For` values had no visible effect (84 shuffled requests in 6 variants, up to three fake addresses). Both endpoints use the same code |
| **Confirmed** | A request that brings its own `CF-Connecting-IP` is refused at the edge with 403 (error 1000). A forged `True-Client-IP` is not refused |
| **Inferred** | The app used the address of a changing Render proxy instead of the visitor's. The chosen addresses were not recorded, so this is not proven |
| **Inferred** | Different visitors could share a quota. This was not tested with 1.0.1. With 1.0.2, a phone on another network had its own quota (observed by the author) |
| **Not excluded** | Other ways to influence the old identity. Only the variants above were tried |

### The fix

`CLIENT_IP_HEADER=cf-connecting-ip` makes the app read the visitor's address from that one header and ignore all forwarding headers and the connection address. Addresses are grouped as before: IPv4 written as IPv6 counts as IPv4, and IPv6 counts per /64 network.

- **Missing, invalid, repeated, or a list of addresses:** `/api/query` and `/api/quota` answer 503. Nothing is counted for the visitor or the global budget, and no paid call is made. It is 503 and not 400, because the visitor cannot cause or repair it. The log names the header, never an address.
- **`/health` does not depend on the identity.** It stays 200 even when every question is refused, so also watch the 503 rate of `/api/quota`.
- **Together with `TRUSTED_PROXY_HOPS` above 0,** the app refuses to start: two sources of identity would be ambiguous.
- **No other header is accepted** as a value. The setting is off by default.

### Why the header can be trusted here, and only here

A header is only as trustworthy as the path it takes:

- **Public requests:** [Render documents](https://render.com/articles/host-pocketbase-on-render) that Cloudflare adds `CF-Connecting-IP` and refuses requests that already contain it. The refusal was also tested.
- **Private network:** Render also documents that requests between services in the same workspace and region bypass Cloudflare and can contain any value. Such a service could pretend to be any visitor. Only trusted services may run there.
- **Assumption:** Render's servers cannot be reached publicly without passing Cloudflare. Cloudflare [recommends authenticating that connection](https://developers.cloudflare.com/fundamentals/reference/http-headers/) before relying on the header. Render operates it, so this project cannot check it.
- **On any other host, leave the setting off.** Nobody checks the header there, and everyone can forge it.

### Remaining limits

- A visitor with both IPv4 and IPv6 can have two quotas. People behind one shared address have one together.
- The global query budget still applies to everyone together. It limits the number of questions, not money: use spending limits at the providers.
- **Do not go back to 1.0.1 if 1.0.2 has a problem:** that restores this one. Suspend the backend until it is fixed.

## Verification

| Check | Result |
|---|---|
| Backend 1.0.2 tests inside the final image, no network, read-only | 741 passed |
| Backend 1.0.2 with a real Redis and two server processes | 40 parallel requests of one visitor: exactly 5 accepted. 30 parallel visitors: the global budget held exactly. Requests without a valid identity: 503, nothing written to Redis |
| Frontend lint, types, tests, build | Clean, 88 passed |
| `pip check`, `pip-audit`, `npm audit` | No conflicts, no known vulnerabilities |
| The five PDFs in the final image | All fingerprints match |
| Search corpus | 2,922 chunks, same hash as in image 1.0.0 |
| Frozen evaluation files | Unchanged |
| Secrets in every layer of both images | 0 matches for the real keys, no `.env` files |
| Both containers together | Healthy; 422, 413, 415 and 403 for bad requests, none of them counted |
| Frontend with `PORT=10000`, HSTS and an https API address | Listens on 0.0.0.0:10000, correct headers, a new nonce per request |
| Production mode with missing keys, memory store or http origin | Refuses to start |

**Testing the final image without adding test tools to it:** pip is gone from the image. Install the test tools into a Docker volume from the base image, mount the volume read-only, and add it at the **end** of Python's search path. Everything the image has itself is then taken from the image.

## Debugging the distroless frontend

There is no shell, so `docker exec -it <container> sh` does not work. Use instead:

- `docker logs <container>` for output and errors.
- `docker exec <container> /nodejs/bin/node -e "..."` to inspect something with Node. In Git Bash on Windows, set `MSYS_NO_PATHCONV=1` first.
- `docker debug <container>` (Docker Desktop), which brings its own tools.
- `docker build --target build frontend` for the build stage, which has a shell and npm.

A hosting platform's web shell will not work either. Health checks over HTTP do, because they come from outside.

## Updating

1. Look up the new digest: `docker buildx imagetools inspect <image:tag>`.
2. Change it in the Dockerfile. The distroless tag names no exact Node version, so confirm it with `docker run --rm <image> --version`.
3. Rebuild, run the tests, scan both images again and update this page.
