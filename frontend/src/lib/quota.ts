/**
 * Quota display helpers. The numbers always come from the backend (headers or
 * GET /api/quota); the frontend never decides on its own whether a query is allowed.
 */

import type { QuotaInfo } from "./api";

/**
 * "5 queries per rolling 24 hours", built from the backend's own numbers (Step 15A.1),
 * so the text can never contradict the limit that is really enforced.
 * The window is ROLLING, not a calendar day.
 */
export function describeLimit({ limit, windowSeconds }: Pick<QuotaInfo, "limit" | "windowSeconds">): string {
  const queries = limit === 1 ? "1 query" : `${limit} queries`;
  if (!windowSeconds) return `${queries} per rolling period`; // the window was not reported
  // Whole hours read best; any other window is shown in minutes.
  const inHours = windowSeconds % 3600 === 0;
  const amount = inHours ? windowSeconds / 3600 : Math.ceil(windowSeconds / 60);
  const unit = inHours ? "hour" : "minute";
  return `${queries} per rolling ${amount} ${unit}${amount === 1 ? "" : "s"}`;
}

/** The policy line under the question box. null = the backend has not reported a quota (yet). */
export function quotaPolicyText(quota: QuotaInfo | null): string {
  return quota ? `Public demo limit: ${describeLimit(quota)}.` : "Public demo: the number of queries is limited.";
}

/** "Resets in 3h 12m" / "Resets in 4m" / "Resets in under a minute". */
export function formatResetIn(seconds: number): string {
  if (seconds < 60) return "Resets in under a minute";
  // Math.ceil: never promise a reset earlier than it really happens.
  const totalMinutes = Math.ceil(seconds / 60);
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  if (hours === 0) return `Resets in ${minutes}m`;
  return minutes === 0 ? `Resets in ${hours}h` : `Resets in ${hours}h ${minutes}m`;
}
