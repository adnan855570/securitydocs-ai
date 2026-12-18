/**
 * Step 14: the Content-Security-Policy built for every page request.
 * The policy is checked as text here; the real browser behaviour (no CSP
 * violations, page works) is verified against `next start` / `next dev`.
 */
import { describe, expect, it } from "vitest";

import { buildCsp, createNonce } from "./csp";

const directive = (csp: string, name: string) =>
  csp.split("; ").find((part) => part.startsWith(`${name} `)) ?? "";

describe("buildCsp", () => {
  const production = buildCsp({ nonce: "abc123", apiBaseUrl: "http://127.0.0.1:8000", isDev: false });

  it("allows only nonce-carrying scripts in production (no unsafe-inline, no unsafe-eval)", () => {
    const scripts = directive(production, "script-src");
    expect(scripts).toBe("script-src 'self' 'nonce-abc123' 'strict-dynamic'");
    expect(production).not.toContain("unsafe-inline");
    expect(production).not.toContain("unsafe-eval");
  });

  it("adds unsafe-eval ONLY for next dev (React debugging), still no unsafe-inline", () => {
    const dev = buildCsp({ nonce: "n", apiBaseUrl: "http://127.0.0.1:8000", isDev: true });
    expect(directive(dev, "script-src")).toContain("'unsafe-eval'");
    expect(dev).not.toContain("unsafe-inline");
  });

  it("lets the page talk only to itself and the configured API origin", () => {
    expect(directive(production, "connect-src")).toBe("connect-src 'self' http://127.0.0.1:8000");
    const withPath = buildCsp({ nonce: "n", apiBaseUrl: "https://api.example/v1/", isDev: false });
    expect(directive(withPath, "connect-src")).toBe("connect-src 'self' https://api.example");
  });

  it("blocks plugins, base-tag rewriting and framing", () => {
    for (const rule of ["object-src 'none'", "base-uri 'none'", "frame-ancestors 'none'", "form-action 'self'"]) {
      expect(production).toContain(rule);
    }
  });

  it("upgrades insecure requests only for an HTTPS deployment", () => {
    expect(production).not.toContain("upgrade-insecure-requests");
    const https = buildCsp({ nonce: "n", apiBaseUrl: "https://api.example", isDev: false });
    expect(https).toContain("upgrade-insecure-requests");
  });

  it("a malformed API URL adds no connect-src host", () => {
    const broken = buildCsp({ nonce: "n", apiBaseUrl: "not a url", isDev: false });
    expect(directive(broken, "connect-src")).toBe("connect-src 'self'");
  });
});

describe("createNonce", () => {
  it("is different on every call and is safe to put in a header", () => {
    const nonces = new Set(Array.from({ length: 50 }, createNonce));
    expect(nonces.size).toBe(50);
    for (const nonce of nonces) expect(nonce).toMatch(/^[A-Za-z0-9+/=]{20,}$/);
  });
});
