# Production incident: unstable client identity

| | |
|---|---|
| Found | 2026-12-19, during acceptance testing of the first public deployment |
| Severity | Medium: the per-visitor limit was unreliable. The limit for all visitors together was not affected |
| Fixed in | Backend 1.0.2, commit [`000a494`](https://github.com/adnan855570/securitydocs-ai/commit/000a494407c4ae34406539159ab508688e79010a) |
| Status | Resolved for the tested scenarios |

Every statement below belongs to one of three groups: **confirmed** by a test, **observed by the author** in production, or **inferred**.

## What happened

The demo allows each visitor 10 questions in 24 hours, counted per network address. After the deployment, `GET /api/quota` gave the same visitor different answers: sometimes 9 questions left, sometimes 10. At first, this seemed to depend on a forged `X-Forwarded-For` header.

## Investigation

Only free, read-only quota requests were used.

| Test | Result |
|---|---|
| 24 identical requests on one connection, no forged header | Two different quotas, at random |
| 84 requests in random order: no header, 1, 2 or 3 fake addresses, garbage, new and reused connections | Every variant returned both quotas |
| A request with its own `CF-Connecting-IP` header | Refused at the edge with 403 (Cloudflare error 1000) |
| A request with its own `True-Client-IP` header | Not refused |

The larger sample changed the diagnosis: the identity changed **without** any forged header.

**Confirmed**
- One visitor had at least two quota identities.
- `/api/query` and `/api/quota` used the same code, so the endpoints did not disagree with each other.
- The tested forged headers had no visible effect.

**Inferred, not proven**
- The application used the address of a changing proxy inside the hosting platform instead of the visitor's. The addresses were never recorded.
- Different visitors could share one quota.

**Not established**
- No forged header was shown to bypass the old limit. Ways that were not tried cannot be excluded.

## Why counting proxies was not reliable

The old code took the visitor's address from a fixed position in `X-Forwarded-For`. That position depends on how many proxies add an entry, and the platform does not publish this number. Too low a number selects a proxy. Too high a number selects an entry that the visitor can write. Guessing a better number would have replaced a visible problem with a hidden one.

## The fix

The setting `CLIENT_IP_HEADER=cf-connecting-ip` makes the application read the address from one header that the platform [documents](https://render.com/articles/host-pocketbase-on-render): Cloudflare sets it on public requests and refuses requests that already contain it.

- **Off by default.** On a host without this guarantee, anyone could forge the header.
- **Strict.** There must be exactly one header with exactly one valid address. IPv4 written as IPv6 counts as IPv4, and IPv6 counts per /64 network.
- **Fails closed.** Otherwise the API answers 503 before anything is counted and before any paid call. It never falls back to the proxy address. It is 503 and not 400, because the visitor cannot cause or repair the problem.
- **No ambiguity.** The application refuses to start if a proxy count is configured as well.
- **Health check unaffected.** `/health` does not need an identity.

The counting itself did not change: a Redis script checks and records each question in one atomic step.

## Verification before release

- 51 new tests: changing proxies, forged, missing, invalid and repeated headers, different visitors, conflicting settings, and refusal before any counting or paid work.
- The final image with a real Redis and two server processes: 40 parallel requests from one visitor, exactly 5 accepted (the test limit). 30 parallel visitors: the limit for everyone together held exactly. Requests without an identity left nothing in Redis.
- All three [CI jobs](https://github.com/adnan855570/securitydocs-ai/actions/runs/50476750512) passed. The image was then published to a private registry, and its digest matched the tested image.

## Production acceptance

**The first attempt failed.** The new image was running, but the new environment variables were missing, so the fix was not active. After both were set, the author observed:

| Test | Observed result |
|---|---|
| One live question | Answered with a citation; the quota fell from 10 to 9 |
| 30 quota requests | All showed 9 of 10 |
| One, several and repeated `X-Forwarded-For` headers | All showed 9 of 10 |
| A forged `CF-Connecting-IP` header | Refused with 403, error 1000 |
| A phone on mobile data | Its own quota, 10 of 10 |

A repeat on the same day, run separately from the author's tests, gave the same results from the first network: 8 of 8 requests consistent, the forged header refused, and one further question counted exactly once.

The reset time varied by one second between requests. The code explains this: the remaining time is rounded up to whole seconds and then added to the current time, whose fraction is cut off.

## What remains

- **Trust in the platform.** The fix relies on Cloudflare setting the header, and on the servers not being publicly reachable without Cloudflare. The second point is an assumption.
- **Private network.** Requests between services in the same workspace and region skip Cloudflare and could contain any value. The author confirmed that only this project's own services run there.
- **Addresses are not people.** People behind one shared address share a quota. A visitor with several networks has several.
- **The limit for everyone together counts questions, not money.** Spending limits are set separately at the providers.

This shows that the tested scenarios work. It does not prove that no other way around the limit exists.

## Lessons

1. **Take enough samples.** Three matching rounds suggested the wrong cause. 84 shuffled requests corrected it.
2. **Prefer a documented guarantee to a number that happens to work.**
3. **Test the deployed configuration, not only the code.** A correct image with missing settings still has the old problem.
4. **Fail closed, and make it visible.** A clear 503 is easier to find than a limit that quietly does not hold.
5. **A green health check does not mean that the security controls work.**
