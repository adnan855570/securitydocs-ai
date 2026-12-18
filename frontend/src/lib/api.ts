/**
 * Typed client for the SecurityDocs FastAPI backend.
 *
 * The browser talks ONLY to our FastAPI API (never to OpenRouter or Pinecone).
 * No secrets live here: the only setting is the public API base URL.
 *
 * Cost safety: `queryRag` makes exactly ONE request and never retries,
 * because every accepted question costs real money and consumes quota.
 */

// NEXT_PUBLIC_* variables are inlined into the browser bundle at build time,
// so this must never hold a secret. The fallback is the local development API.
export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

/** Longest question the backend accepts (mirrors MAX_QUESTION_CHARS in pipeline.py). */
export const MAX_QUESTION_CHARS = 1000;

/** Give up on a query after this long (backend: retrieval + a 60 s generation timeout). */
export const QUERY_TIMEOUT_MS = 90_000;

// `interface` describes the shape of an object (TypeScript checks it at compile time).
/** One evidence chunk, described only by trusted backend metadata. */
export interface SourceReference {
  source_id: number;
  chunk_id: string;
  document: string;
  document_title: string;
  document_type: string;
  page_number: number;
  // `| null` = the backend may send null for "not available".
  page_end: number | null;
  section: string | null;
  section_title: string | null;
  control_family: string | null;
  control_id: string | null;
  control_title: string | null;
  control_enhancement: string | null;
  csf_function: string | null;
  csf_category: string | null;
  rerank_rank: number;
  rerank_score: number;
  retrieval_method: string | null;
}

export interface TokenUsage {
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  reasoning_tokens: number | null;
  cost: number | null;
}

export interface Latency {
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
}

/** The POST /api/query response (mirrors app/generation/models.py RAGAnswer). */
export interface RAGAnswer {
  question: string;
  answer: string;
  abstained: boolean;
  citations: SourceReference[];
  retrieved_evidence: SourceReference[];
  invalid_citation_ids: number[];
  generation_model: string;
  retrieval_method: string | null;
  evidence_count: number;
  finish_reason: string | null;
  usage: TokenUsage;
  latency: Latency;
}

/** Quota state as reported by the backend (the backend is always authoritative). */
export interface QuotaInfo {
  limit: number;
  remaining: number;
  /** Seconds until the oldest counted query stops counting; null = unknown or nothing counted. */
  resetAfterSeconds: number | null;
  /** Length of the rolling window in seconds; missing when a response does not report it. */
  windowSeconds?: number;
}

export interface CorpusDocument {
  id: string;
  title: string;
  publisher: string;
  file: string;
}

/** What went wrong, in user-facing categories (never raw server text). */
export type ApiErrorKind =
  | "validation" // 400 / 422
  | "rate_limited" // 429
  | "provider" // 502: the answer generation service misbehaved
  | "unavailable" // 503: retrieval or generation temporarily unavailable
  | "budget_exhausted" // 503 + error "budget_exhausted": the demo's overall budget is used up (Step 14)
  | "timeout" // 504 or our own client-side timeout
  | "server" // 500 or anything unexpected
  | "network"; // the API could not be reached at all

/** An Error subclass carrying the category plus any quota information. */
export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly quota: QuotaInfo | null;

  constructor(kind: ApiErrorKind, status: number | null, quota: QuotaInfo | null = null) {
    super(`API error: ${kind}`);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.quota = quota;
  }
}

/** Map an HTTP status code to a user-facing error category. */
export function errorKindForStatus(status: number): ApiErrorKind {
  // 413 = body too large, 415 = not JSON (Step 14 request guard): both mean "not accepted".
  if (status === 400 || status === 413 || status === 415 || status === 422) return "validation";
  if (status === 429) return "rate_limited";
  if (status === 502) return "provider";
  if (status === 503) return "unavailable";
  if (status === 504) return "timeout";
  return "server";
}

/** Read the integer value of a header, or null when it is missing or malformed. */
function intHeader(headers: Headers, name: string): number | null {
  const raw = headers.get(name);
  if (raw === null) return null;
  const value = Number.parseInt(raw, 10);
  return Number.isFinite(value) && value >= 0 ? value : null;
}

/** Window length from "RateLimit-Policy: 5;w=86400" (w = seconds), if the header is present. */
function windowFromPolicy(headers: Headers): number | undefined {
  // \d+ in parentheses is captured as match[1].
  const match = /;\s*w=(\d+)/.exec(headers.get("RateLimit-Policy") ?? "");
  return match ? Number.parseInt(match[1], 10) : undefined;
}

/**
 * Quota from the RateLimit-* response headers (exposed by the API's CORS config).
 * RateLimit-Reset is a number of SECONDS from now; 0 means nothing is counted.
 */
export function quotaFromHeaders(headers: Headers): QuotaInfo | null {
  const limit = intHeader(headers, "RateLimit-Limit");
  const remaining = intHeader(headers, "RateLimit-Remaining");
  if (limit === null || remaining === null) return null;
  const reset = intHeader(headers, "RateLimit-Reset");
  return {
    limit,
    remaining,
    resetAfterSeconds: reset && reset > 0 ? reset : null,
    windowSeconds: windowFromPolicy(headers),
  };
}

/** Quota details from a 429 body (falls back to the headers). */
async function quotaFrom429(response: Response): Promise<QuotaInfo | null> {
  const fromHeaders = quotaFromHeaders(response.headers);
  try {
    const body = (await response.json()) as { limit?: number; retry_after_seconds?: number };
    if (typeof body.limit === "number") {
      const retry = typeof body.retry_after_seconds === "number" ? body.retry_after_seconds : null;
      return {
        limit: body.limit,
        remaining: 0,
        resetAfterSeconds: retry ?? fromHeaders?.resetAfterSeconds ?? null,
        windowSeconds: fromHeaders?.windowSeconds,
      };
    }
  } catch {
    // Not JSON: fall back to the headers only.
  }
  return fromHeaders ? { ...fromHeaders, remaining: 0 } : null;
}

/** True when a 503 body says the demo's GLOBAL budget is used up (only the `error` code is read). */
async function isBudgetExhausted(response: Response): Promise<boolean> {
  try {
    const body = (await response.clone().json()) as { error?: unknown };
    return body.error === "budget_exhausted";
  } catch {
    return false; // not JSON: a plain "unavailable"
  }
}

export interface QueryResult {
  answer: RAGAnswer;
  quota: QuotaInfo | null;
}

/**
 * Ask one question. Exactly ONE request: no automatic retry (each accepted
 * question costs money and quota). Throws ApiError for every failure.
 *
 * AbortController lets us cancel fetch(): if the server has not answered
 * within `timeoutMs`, we abort and report a timeout instead of waiting forever.
 */
export async function queryRag(question: string, timeoutMs: number = QUERY_TIMEOUT_MS): Promise<QueryResult> {
  const controller = new AbortController();
  // setTimeout returns an id we must clear, or the timer would fire later.
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  try {
    // `await` pauses this async function until the HTTP response (headers) arrives.
    response = await fetch(`${API_BASE_URL}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
  } catch {
    clearTimeout(timer);
    // An aborted request means our timeout fired; anything else = unreachable API.
    throw new ApiError(controller.signal.aborted ? "timeout" : "network", null);
  }

  try {
    if (response.status === 429) {
      throw new ApiError("rate_limited", 429, await quotaFrom429(response));
    }
    if (response.status === 503 && (await isBudgetExhausted(response))) {
      throw new ApiError("budget_exhausted", 503, quotaFromHeaders(response.headers));
    }
    if (!response.ok) {
      // Error bodies are never shown to the user: only the category is used.
      throw new ApiError(errorKindForStatus(response.status), response.status, quotaFromHeaders(response.headers));
    }
    const answer = (await response.json()) as RAGAnswer;
    return { answer, quota: quotaFromHeaders(response.headers) };
  } catch (error) {
    if (error instanceof ApiError) throw error;
    // Body could not be read (aborted mid-download or invalid JSON).
    throw new ApiError(controller.signal.aborted ? "timeout" : "server", response.status);
  } finally {
    clearTimeout(timer);
  }
}

/** The current quota of this browser's client IP. Reading it never consumes a query. */
export async function getQuota(): Promise<QuotaInfo | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/quota`);
    if (!response.ok) return null;
    const body = (await response.json()) as {
      limit: number;
      remaining: number;
      reset_after_seconds: number;
      window_seconds?: number;
    };
    return {
      limit: body.limit,
      remaining: body.remaining,
      resetAfterSeconds: body.reset_after_seconds > 0 ? body.reset_after_seconds : null,
      windowSeconds: body.window_seconds,
    };
  } catch {
    // Quota is a display hint only; the backend still enforces it on every query.
    return null;
  }
}

/** The public list of indexed documents (null if the API is unreachable). */
export async function getCorpus(): Promise<CorpusDocument[] | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/corpus`);
    if (!response.ok) return null;
    const body = (await response.json()) as { documents: CorpusDocument[] };
    return body.documents;
  } catch {
    return null;
  }
}
