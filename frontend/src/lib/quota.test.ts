import { describe, expect, it } from "vitest";

import { describeLimit, formatResetIn, quotaPolicyText } from "./quota";

describe("formatResetIn", () => {
  it.each([
    [30, "Resets in under a minute"],
    [60, "Resets in 1m"],
    [61, "Resets in 2m"], // rounded UP: never promise an earlier reset
    [3600, "Resets in 1h"],
    [86_100, "Resets in 23h 55m"],
  ])("%i seconds -> %s", (seconds, expected) => {
    expect(formatResetIn(seconds)).toBe(expected);
  });
});

describe("quota policy text", () => {
  // Each row: limit, window in seconds, expected words.
  it.each([
    [5, 86_400, "5 queries per rolling 24 hours"],
    [10, 3600, "10 queries per rolling 1 hour"],
    [1, 5400, "1 query per rolling 90 minutes"],
    [5, undefined, "5 queries per rolling period"],
  ])("limit %i, window %s", (limit, windowSeconds, expected) => {
    expect(describeLimit({ limit, windowSeconds })).toBe(expected);
  });

  it("names no number while the backend has not reported one", () => {
    expect(quotaPolicyText(null)).not.toMatch(/\d/);
  });
});
