import { describe, expect, it, vi } from "vitest";

import { ApiError, API_BASE_URL, getQuota, queryRag } from "./api";

/** A JSON Response with optional headers (what fetch() would resolve to). */
function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });
}

const QUOTA_HEADERS = { "RateLimit-Limit": "5", "RateLimit-Remaining": "4", "RateLimit-Reset": "86399" };

describe("queryRag", () => {
  it("POSTs the question once and returns the answer with the quota from headers", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ answer: "ok [1]" }, 200, QUOTA_HEADERS));
    vi.stubGlobal("fetch", fetchMock);

    const result = await queryRag("What does IR-4 require?");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${API_BASE_URL}/api/query`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ question: "What does IR-4 require?" });
    expect(result.quota).toEqual({ limit: 5, remaining: 4, resetAfterSeconds: 86399 });
  });

  it("turns a 429 into a rate_limited error with reset information", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({ error: "rate_limited", limit: 5, remaining: 0, retry_after_seconds: 3600 }, 429, {
          ...QUOTA_HEADERS,
          "RateLimit-Remaining": "0",
          "Retry-After": "3600",
        }),
      ),
    );
    const error = await queryRag("q").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      kind: "rate_limited",
      status: 429,
      quota: { limit: 5, remaining: 0, resetAfterSeconds: 3600 },
    });
  });

  it.each([
    [422, "validation"],
    [400, "validation"],
    [500, "server"],
    [502, "provider"],
    [503, "unavailable"],
    [504, "timeout"],
  ])("maps HTTP %i to %s without exposing the body", async (status, kind) => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ detail: "internal secret detail" }, status)));
    const error = (await queryRag("q").catch((caught: unknown) => caught)) as ApiError;
    expect(error.kind).toBe(kind);
    expect(error.message).not.toContain("secret");
  });

  it("reports an unreachable API as a network error and does not retry", async () => {
    const fetchMock = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    vi.stubGlobal("fetch", fetchMock);
    const error = (await queryRag("q").catch((caught: unknown) => caught)) as ApiError;
    expect(error.kind).toBe("network");
    expect(fetchMock).toHaveBeenCalledTimes(1); // no automatic retry of a paid request
  });

  it("aborts after the timeout and reports a timeout", async () => {
    // A fetch that never answers, but rejects when its AbortSignal fires.
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url: string, init?: RequestInit) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
          }),
      ),
    );
    const error = (await queryRag("q", 20).catch((caught: unknown) => caught)) as ApiError;
    expect(error.kind).toBe("timeout");
  });
});

describe("quota window", () => {
  it("is read from the RateLimit-Policy header", async () => {
    const headers = { ...QUOTA_HEADERS, "RateLimit-Policy": "5;w=86400" };
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ answer: "ok" }, 200, headers)));
    expect((await queryRag("q")).quota).toMatchObject({ limit: 5, windowSeconds: 86400 });
  });
});

describe("getQuota", () => {
  it("reads the quota without consuming it and tolerates failures", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => jsonResponse({ limit: 5, remaining: 5, window_seconds: 86400, reset_after_seconds: 0 })),
    );
    expect(await getQuota()).toEqual({ limit: 5, remaining: 5, resetAfterSeconds: null, windowSeconds: 86400 });

    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("down"))));
    expect(await getQuota()).toBeNull();
  });
});
