// Runs before every test file.
// jest-dom adds DOM assertions such as expect(el).toBeDisabled().
import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

beforeEach(() => {
  // jsdom does not implement scrolling or media queries; provide harmless fakes.
  Element.prototype.scrollIntoView = vi.fn();
  window.matchMedia = vi.fn().mockImplementation((query: string) => ({
    matches: false,
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  // Any un-mocked network call fails loudly instead of reaching a real server.
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.reject(new Error("Unexpected network call in a test"))),
  );
});

afterEach(() => {
  cleanup(); // unmount rendered components between tests
  vi.unstubAllGlobals();
  vi.useRealTimers();
});
