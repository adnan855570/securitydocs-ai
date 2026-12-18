/**
 * Integration tests for the research page. The backend is replaced by a mocked
 * fetch() that answers /api/quota, /api/corpus and /api/query: no network,
 * no cost. user-event simulates real typing, clicking and keyboard input.
 */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { RAGAnswer, SourceReference } from "@/lib/api";
import { ABSTENTION_SENTENCE } from "@/lib/answer";

import { ResearchWorkspace } from "./ResearchWorkspace";

// --- Fixtures ----------------------------------------------------------------------------

function source(id: number, overrides: Partial<SourceReference> = {}): SourceReference {
  return {
    source_id: id,
    chunk_id: `nist-sp-800-53-r5-p${178 + id}-s0`,
    document: "nist-sp-800-53-r5.pdf",
    document_title: "NIST SP 800-53 Rev. 5 Security and Privacy Controls",
    document_type: "pdf",
    page_number: 178 + id,
    page_end: null,
    section: null,
    section_title: null,
    control_family: "IR",
    control_id: "IR-4",
    control_title: null,
    control_enhancement: `IR-4(${id})`,
    csf_function: null,
    csf_category: null,
    rerank_rank: id,
    rerank_score: 1 - id / 10,
    retrieval_method: "reranked",
    ...overrides,
  };
}

const BASE_CONTROL = source(1, { control_enhancement: null, control_title: "INCIDENT HANDLING", page_number: 179 });

function answerFixture(overrides: Partial<RAGAnswer> = {}): RAGAnswer {
  const evidence = [BASE_CONTROL, source(2), source(3), source(4), source(5)];
  return {
    question: "What does control IR-4 Incident Handling require?",
    answer:
      "IR-4 requires organizations to:\n\n* Implement an incident handling capability [1].\n* Coordinate with contingency planning [1, 3].",
    abstained: false,
    citations: [BASE_CONTROL, evidence[2]],
    retrieved_evidence: evidence,
    invalid_citation_ids: [],
    generation_model: "google/gemini-3.1-flash-lite",
    retrieval_method: "reranked",
    evidence_count: 5,
    finish_reason: "stop",
    usage: { input_tokens: 1500, output_tokens: 90, total_tokens: 1590, reasoning_tokens: 0, cost: 0.0005 },
    latency: { retrieval_ms: 2200, generation_ms: 2400, total_ms: 4600 },
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });
}

const quotaHeaders = (remaining: number) => ({
  "RateLimit-Limit": "5",
  "RateLimit-Remaining": String(remaining),
  "RateLimit-Reset": "86399",
});

interface ApiMock {
  quotaRemaining?: number;
  /** Builds the /api/quota response; overrides quotaRemaining. May return a pending promise. */
  quota?: () => Response | Promise<Response>;
  /** Builds the /api/query response; may return a pending promise. */
  query?: () => Response | Promise<Response>;
}

/** Install a fake backend; returns the fetch mock so tests can count calls. */
function mockApi({ quotaRemaining = 5, quota, query = () => jsonResponse(answerFixture(), 200, quotaHeaders(4)) }: ApiMock = {}) {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.endsWith("/api/quota")) {
      if (quota) return quota();
      return jsonResponse({
        limit: 5,
        remaining: quotaRemaining,
        window_seconds: 86400,
        reset_after_seconds: quotaRemaining < 5 ? 7200 : 0,
      });
    }
    if (url.endsWith("/api/corpus")) {
      return jsonResponse({
        count: 2,
        documents: [
          {
            id: "nist-sp-800-53-r5",
            title: "NIST SP 800-53 Rev. 5 Security and Privacy Controls",
            publisher: "NIST",
            file: "nist-sp-800-53-r5.pdf",
          },
          {
            id: "cisa-zero-trust-maturity-model-v2",
            title: "CISA Zero Trust Maturity Model v2",
            publisher: "CISA",
            file: "cisa-zero-trust-maturity-model-v2.pdf",
          },
        ],
      });
    }
    if (url.endsWith("/api/query")) return query();
    throw new Error(`Unexpected URL ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const queryCalls = (fetchMock: ReturnType<typeof mockApi>) =>
  fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/api/query")).length;

const quotaCalls = (fetchMock: ReturnType<typeof mockApi>) =>
  fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/api/quota")).length;

/** A /api/quota body as the backend sends it. */
const quotaBody = (remaining: number, overrides: Record<string, number> = {}) =>
  jsonResponse({ limit: 5, remaining, window_seconds: 86400, reset_after_seconds: remaining < 5 ? 7200 : 0, ...overrides });

async function renderPage() {
  const user = userEvent.setup();
  render(<ResearchWorkspace />);
  // Wait for the initial quota request to be reflected in the UI.
  await screen.findByText(/queries remaining/);
  return user;
}

const textbox = () => screen.getByLabelText("Research question");
const askButton = () => screen.getByRole("button", { name: /^ask/i });

async function ask(user: ReturnType<typeof userEvent.setup>, question = "What does IR-4 require?") {
  await user.type(textbox(), question);
  await user.click(askButton());
}

// --- Tests -------------------------------------------------------------------------------

describe("initial page", () => {
  it("shows the heading, composer, examples, quota policy and corpus", async () => {
    mockApi();
    await renderPage();
    expect(
      screen.getByRole("heading", { level: 1, name: /search cybersecurity standards with evidence/i }),
    ).toBeInTheDocument();
    expect(textbox()).toHaveAttribute("maxLength", "1000");
    expect(screen.getByRole("button", { name: /What does control IR-4/ })).toBeInTheDocument();
    expect(screen.getByText("5 of 5 queries remaining")).toBeInTheDocument();
    expect(screen.getByText("Public demo limit: 5 queries per rolling 24 hours.")).toBeInTheDocument();
    expect(await screen.findByText("CISA Zero Trust Maturity Model v2")).toBeInTheDocument();
    expect(screen.queryByText(/today/i)).not.toBeInTheDocument();
  });
});

describe("query composer", () => {
  it("does not submit an empty or whitespace-only question", async () => {
    const fetchMock = mockApi();
    const user = await renderPage();
    expect(askButton()).toBeDisabled();
    await user.type(textbox(), "   {Enter}");
    expect(askButton()).toBeDisabled();
    expect(queryCalls(fetchMock)).toBe(0);
  });

  it("shows a character counter near the 1000-character limit and blocks longer input", async () => {
    const fetchMock = mockApi();
    const user = await renderPage();
    fireEvent.change(textbox(), { target: { value: "a".repeat(1000) } });
    expect(screen.getByText("1000 / 1000")).toBeInTheDocument();
    expect(askButton()).toBeEnabled();
    // A value longer than the limit (e.g. injected programmatically) cannot be sent.
    fireEvent.change(textbox(), { target: { value: "a".repeat(1001) } });
    expect(askButton()).toBeDisabled();
    textbox().focus();
    await user.keyboard("{Enter}");
    expect(queryCalls(fetchMock)).toBe(0);
  });

  it("Shift+Enter adds a new line instead of submitting", async () => {
    const fetchMock = mockApi();
    const user = await renderPage();
    await user.type(textbox(), "line one{Shift>}{Enter}{/Shift}line two");
    expect(textbox()).toHaveValue("line one\nline two");
    expect(queryCalls(fetchMock)).toBe(0);
  });

  it("an example question fills the composer without sending it", async () => {
    const fetchMock = mockApi();
    const user = await renderPage();
    await user.click(screen.getByRole("button", { name: /Should organizations force users/ }));
    expect(textbox()).toHaveValue("Should organizations force users to change their passwords periodically?");
    expect(textbox()).toHaveFocus();
    expect(queryCalls(fetchMock)).toBe(0);
  });
});

describe("loading and duplicate prevention", () => {
  it("shows an honest loading state and sends only one request for repeated submits", async () => {
    // A query that stays pending until we resolve it.
    let release!: (response: Response) => void;
    const fetchMock = mockApi({ query: () => new Promise<Response>((resolve) => (release = resolve)) });
    const user = await renderPage();

    await user.type(textbox(), "What does IR-4 require?");
    await user.click(askButton());
    expect(await screen.findByText("Searching the standards corpus…")).toBeInTheDocument();
    const searching = screen.getByRole("button", { name: /searching/i });
    expect(searching).toBeDisabled();

    // Clicking again and pressing Enter while in flight: still exactly one request.
    await user.click(searching);
    await user.type(textbox(), "{Enter}");
    expect(queryCalls(fetchMock)).toBe(1);

    await act(async () => release(jsonResponse(answerFixture(), 200, quotaHeaders(4))));
    expect(await screen.findByRole("heading", { name: "Answer" })).toBeInTheDocument();
    expect(queryCalls(fetchMock)).toBe(1);
  });
});

describe("successful answer", () => {
  it("renders the answer, citation chips, source metadata and the backend quota", async () => {
    mockApi();
    const user = await renderPage();
    await ask(user);

    const answer = await screen.findByRole("region", { name: "Answer" });
    expect(within(answer).getByText(/Implement an incident handling capability/)).toBeInTheDocument();
    // [1] appears twice ([1] and [1, 3]); [3] once.
    expect(within(answer).getAllByRole("button", { name: "Show source 1" })).toHaveLength(2);
    expect(within(answer).getByRole("button", { name: "Show source 3" })).toBeInTheDocument();
    expect(within(answer).getByText(/2 cited · 5 retrieved · 4.6 s/)).toBeInTheDocument();

    const cited = screen.getByRole("region", { name: /cited sources/i });
    const card = within(cited).getByRole("article", { name: /Source 1:/ });
    expect(within(card).getByText("IR-4 — INCIDENT HANDLING")).toBeInTheDocument();
    expect(within(card).getByText("p. 179")).toBeInTheDocument();
    // Only the 2 cited sources are cards, not all 5 retrieved passages.
    expect(within(cited).getAllByRole("article")).toHaveLength(2);

    expect(screen.getByText("4 of 5 queries remaining")).toBeInTheDocument();
  });

  it("keeps retrieved evidence separate and marks what was not cited", async () => {
    mockApi();
    const user = await renderPage();
    await ask(user);
    await screen.findByRole("region", { name: "Answer" });

    await user.click(screen.getByText("Retrieved evidence"));
    expect(screen.getAllByText("Cited")).toHaveLength(2);
    expect(screen.getAllByText("Not cited")).toHaveLength(3);
    expect(screen.getByText(/Retrieved does not mean cited/)).toBeInTheDocument();
  });

  it("clicking a citation focuses and highlights its source card", async () => {
    mockApi();
    const user = await renderPage();
    await ask(user);
    const answer = await screen.findByRole("region", { name: "Answer" });

    await user.click(within(answer).getByRole("button", { name: "Show source 3" }));
    const card = screen.getByRole("article", { name: /Source 3:/ });
    expect(card).toHaveFocus();
    expect(card).toHaveAttribute("data-highlighted", "true");
    expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({ behavior: "smooth", block: "nearest" });
    // The answer text itself is unchanged by the interaction.
    expect(within(answer).getByText(/Coordinate with contingency planning/)).toBeInTheDocument();
  });

  it("uses instant scrolling when the visitor prefers reduced motion", async () => {
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes("reduce"),
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    mockApi();
    const user = await renderPage();
    await ask(user);
    const answer = await screen.findByRole("region", { name: "Answer" });
    await user.click(within(answer).getAllByRole("button", { name: "Show source 1" })[0]);
    expect(Element.prototype.scrollIntoView).toHaveBeenCalledWith({ behavior: "auto", block: "nearest" });
  });

  it("renders model output as text: no HTML elements, no links", async () => {
    mockApi({
      query: () =>
        jsonResponse(
          answerFixture({ answer: '<img src=x onerror="alert(1)"> see [click](javascript:alert(1)) **bold** [1]' }),
          200,
          quotaHeaders(4),
        ),
    });
    const user = await renderPage();
    await ask(user);
    const answer = await screen.findByRole("region", { name: "Answer" });
    expect(answer.querySelector("img")).toBeNull();
    expect(answer.querySelector("a")).toBeNull();
    expect(within(answer).getByText(/<img src=x onerror/)).toBeInTheDocument();
  });
});

describe("abstention", () => {
  it("shows a neutral 'not established' state instead of an error", async () => {
    mockApi({
      query: () =>
        jsonResponse(answerFixture({ answer: ABSTENTION_SENTENCE, abstained: true, citations: [] }), 200, quotaHeaders(4)),
    });
    const user = await renderPage();
    await ask(user, "Who won the 2014 FIFA World Cup?");
    expect(await screen.findByText("Not established from the available corpus")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("No sources were cited.")).toBeInTheDocument();
  });

  it("also recognises an abstention that cites related context (Step 12 IA-2(1) pattern)", async () => {
    mockApi({
      query: () =>
        jsonResponse(
          answerFixture({
            answer: `${ABSTENTION_SENTENCE} The documents list the enhancement title [1].`,
            abstained: false,
          }),
          200,
          quotaHeaders(4),
        ),
    });
    const user = await renderPage();
    await ask(user);
    expect(await screen.findByText("Not established from the available corpus")).toBeInTheDocument();
    expect(screen.getByText(/only describes related material/)).toBeInTheDocument();
  });
});

describe("errors", () => {
  it.each([
    [422, "Question not accepted"],
    [500, "Something went wrong"],
    [502, "Answer service error"],
    [503, "Service temporarily unavailable"],
    [504, "Request timed out"],
  ])("HTTP %i shows a friendly message without server details", async (status, title) => {
    mockApi({
      query: () =>
        jsonResponse({ detail: "Traceback: secret internal host db-01" }, status, status >= 500 ? quotaHeaders(3) : {}),
    });
    const user = await renderPage();
    await ask(user);
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText(title)).toBeInTheDocument();
    expect(alert.textContent).not.toMatch(/Traceback|secret|db-01/);
    if (status >= 500) expect(within(alert).getByText(/counted toward the demo limit/)).toBeInTheDocument();
  });

  it("a network failure explains that the API cannot be reached", async () => {
    mockApi({
      query: () => {
        throw new TypeError("Failed to fetch");
      },
    });
    const user = await renderPage();
    await ask(user);
    expect(await screen.findByText("Cannot reach the SecurityDocs API")).toBeInTheDocument();
  });

  it("429: explains the rolling limit, shows the reset and disables submitting", async () => {
    const fetchMock = mockApi({
      query: () =>
        jsonResponse(
          { error: "rate_limited", message: "limit", limit: 5, remaining: 0, retry_after_seconds: 7260, reset_at: null },
          429,
          { ...quotaHeaders(0), "Retry-After": "7260" },
        ),
    });
    const user = await renderPage();
    await ask(user);

    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("Query limit reached")).toBeInTheDocument();
    expect(within(alert).getByText(/rolling 24 hours/)).toBeInTheDocument();
    expect(within(alert).getByText("Resets in 2h 1m.")).toBeInTheDocument();
    expect(screen.getByText("0 of 5 queries remaining")).toBeInTheDocument();
    await waitFor(() => expect(textbox()).toBeDisabled());
    expect(askButton()).toBeDisabled();
    expect(queryCalls(fetchMock)).toBe(1);
  });

  it("an exhausted quota reported on page load disables the composer (backend wins)", async () => {
    const fetchMock = mockApi({ quotaRemaining: 0 });
    await renderPage();
    expect(screen.getByText("0 of 5 queries remaining")).toBeInTheDocument();
    expect(screen.getByText(/Resets in 2h/)).toBeInTheDocument();
    expect(textbox()).toBeDisabled();
    expect(askButton()).toBeDisabled();
    expect(queryCalls(fetchMock)).toBe(0);
  });

  // Step 14: new backend refusals.
  it.each([413, 415])("HTTP %i (request guard) shows the 'not accepted' message", async (status) => {
    mockApi({ query: () => jsonResponse({ detail: "Request body too large" }, status) });
    const user = await renderPage();
    await ask(user);
    expect(await screen.findByText("Question not accepted")).toBeInTheDocument();
  });

  it("503 budget_exhausted explains the demo budget and does not claim the attempt counted", async () => {
    mockApi({
      query: () =>
        jsonResponse({ error: "budget_exhausted", message: "x", retry_after_seconds: 3600 }, 503, quotaHeaders(5)),
    });
    const user = await renderPage();
    await ask(user);
    const alert = await screen.findByRole("alert");
    expect(within(alert).getByText("Demo budget reached")).toBeInTheDocument();
    expect(alert.textContent).not.toMatch(/counted toward the demo limit/);
  });
});

// --- Step 15A.1: incomplete answers, numbering and a quota that stays up to date ----------------

describe("answer completeness and numbering", () => {
  it("warns when the model stopped at its length limit and keeps text and citations", async () => {
    mockApi({ query: () => jsonResponse(answerFixture({ finish_reason: "length" }), 200, quotaHeaders(4)) });
    const user = await renderPage();
    await ask(user);
    expect(await screen.findByText("This answer was cut short")).toBeInTheDocument();
    expect(screen.getByText(/Implement an incident handling capability/)).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Show source 1" }).length).toBeGreaterThan(0);
  });

  it("shows no warning for a complete answer", async () => {
    mockApi();
    const user = await renderPage();
    await ask(user);
    await screen.findByText(/Implement an incident handling capability/); // the answer is there
    expect(screen.queryByText("This answer was cut short")).not.toBeInTheDocument();
  });

  it("continues numbered steps after nested bullets", async () => {
    const answer = "1. Prepare [1]\n   - plan\n2. Detect [1]";
    mockApi({ query: () => jsonResponse(answerFixture({ answer }), 200, quotaHeaders(4)) });
    const user = await renderPage();
    await ask(user);
    const step = (await screen.findByText(/Detect/)).closest("ol");
    expect(step).toHaveAttribute("start", "2");
  });
});

describe("quota stays in sync with the backend", () => {
  it("builds the policy text from the reported limit and window", async () => {
    mockApi({ quota: () => quotaBody(10, { limit: 10, window_seconds: 3600, reset_after_seconds: 0 }) });
    await renderPage();
    expect(screen.getByText("Public demo limit: 10 queries per rolling 1 hour.")).toBeInTheDocument();
  });

  it("stays usable with neutral text when the quota cannot be read", async () => {
    const fetchMock = mockApi({ quota: () => jsonResponse({}, 503) });
    render(<ResearchWorkspace />);
    await waitFor(() => expect(quotaCalls(fetchMock)).toBe(1));
    expect(screen.getByText("Public demo: the number of queries is limited.")).toBeInTheDocument();
    expect(textbox()).toBeEnabled();
  });

  it("refreshes when the visitor returns to the tab, but not on every focus", async () => {
    let remaining = 0;
    const fetchMock = mockApi({ quota: () => quotaBody(remaining) });
    await renderPage();
    expect(textbox()).toBeDisabled();

    fireEvent.focus(window); // right after loading: nothing new to learn
    expect(quotaCalls(fetchMock)).toBe(1);

    remaining = 5; // the window has moved on while the tab was in the background
    const later = Date.now() + 11_000;
    const clock = vi.spyOn(Date, "now").mockReturnValue(later);
    fireEvent.focus(window);
    fireEvent(document, new Event("visibilitychange")); // browsers fire both events
    clock.mockRestore();

    expect(await screen.findByText("5 of 5 queries remaining")).toBeInTheDocument();
    expect(textbox()).toBeEnabled();
    expect(quotaCalls(fetchMock)).toBe(2);
  });

  it("refreshes once after a lost connection, because the query may have counted", async () => {
    let remaining = 5;
    const fetchMock = mockApi({
      quota: () => quotaBody(remaining),
      query: () => {
        remaining = 4; // the backend counted the query before the connection broke
        throw new TypeError("Failed to fetch");
      },
    });
    const user = await renderPage();
    await ask(user);
    expect(await screen.findByText("4 of 5 queries remaining")).toBeInTheDocument();
    expect(quotaCalls(fetchMock)).toBe(2);
    expect(queryCalls(fetchMock)).toBe(1); // the paid question itself is never repeated
  });

  it("does not refresh after an invalid question", async () => {
    const fetchMock = mockApi({ query: () => jsonResponse({ detail: "x" }, 422) });
    const user = await renderPage();
    await ask(user);
    await screen.findByText("Question not accepted");
    expect(quotaCalls(fetchMock)).toBe(1);
  });

  it("ignores an older quota reply that arrives after the answer", async () => {
    let release: (response: Response) => void = () => undefined;
    mockApi({ quota: () => new Promise<Response>((resolve) => (release = resolve)) });
    const user = userEvent.setup();
    render(<ResearchWorkspace />);
    await ask(user);
    expect(await screen.findByText("4 of 5 queries remaining")).toBeInTheDocument();

    await act(async () => release(quotaBody(5))); // the reply from before the question
    expect(screen.getByText("4 of 5 queries remaining")).toBeInTheDocument();
  });

  it("unlocks by itself when the window expires, without a refresh loop", async () => {
    vi.useFakeTimers(); // setup file restores real timers after each test
    let remaining = 0;
    // The worst case for a loop: the backend always says "1 second left".
    const fetchMock = mockApi({ quota: () => quotaBody(remaining, { reset_after_seconds: 1 }) });
    render(<ResearchWorkspace />);
    await act(async () => vi.advanceTimersByTimeAsync(0)); // let the first reply arrive
    expect(textbox()).toBeDisabled();

    remaining = 1;
    await act(async () => vi.advanceTimersByTimeAsync(10_000));
    expect(textbox()).toBeEnabled();
    expect(quotaCalls(fetchMock)).toBe(2);

    await act(async () => vi.advanceTimersByTimeAsync(60_000));
    expect(quotaCalls(fetchMock)).toBeLessThanOrEqual(8); // at most one per 10 seconds
  });
});

// --- Step 14: hostile model output and metadata stay inert text ------------------------------

describe("security: rendering untrusted output", () => {
  // Payloads from the Step 14 html-injection checklist. Each must appear as
  // visible TEXT and never become an element, attribute, link or script.
  const PAYLOADS = [
    "<script>alert(1)</script>",
    '<img src=x onerror="alert(1)">',
    '<svg onload="alert(1)"></svg>',
    '<a href="javascript:alert(1)">click</a>',
    "[click](javascript:alert(1)) ![img](https://attacker.example/x.png)",
    "&lt;script&gt;alert(1)&lt;/script&gt; &#60;img src=x onerror=alert(1)&#62;",
    '<iframe src="https://attacker.example"></iframe><form action="https://attacker.example">',
    "[-1] [0] [999999999999999999999] [1,] [1, x] [ 2 ]",
  ];

  it.each(PAYLOADS)("model output %s is rendered as text only", async (payload) => {
    const alertSpy = vi.spyOn(window, "alert").mockImplementation(() => {});
    mockApi({
      query: () => jsonResponse(answerFixture({ answer: `Answer: ${payload} [1]` }), 200, quotaHeaders(4)),
    });
    const user = await renderPage();
    await ask(user);
    const answer = await screen.findByRole("region", { name: "Answer" });
    for (const tag of ["script", "img", "svg", "a", "iframe", "form", "object", "embed"]) {
      expect(answer.querySelector(tag)).toBeNull();
    }
    // No element in the answer carries an event-handler attribute (onerror, onload, ...).
    const withHandlers = Array.from(answer.querySelectorAll("*")).filter((el) =>
      Array.from(el.attributes).some((attr) => attr.name.toLowerCase().startsWith("on")),
    );
    expect(withHandlers).toHaveLength(0);
    // Visible as text (first characters; a huge unknown "[n]" is shown as a number, still text).
    expect(answer.textContent).toContain(payload.slice(0, 9));
    expect(alertSpy).not.toHaveBeenCalled();
  });

  it("citation chips exist only for sources the backend returned", async () => {
    mockApi({
      query: () =>
        jsonResponse(answerFixture({ answer: "Claims [1] [7] [0] [999999999999] [3]." }), 200, quotaHeaders(4)),
    });
    const user = await renderPage();
    await ask(user);
    const answer = await screen.findByRole("region", { name: "Answer" });
    const chips = within(answer).queryAllByRole("button", { name: /^Show source/ });
    const labels = chips.map((chip) => chip.getAttribute("aria-label"));
    // Only 1 and 3 are cited sources in the fixture; the rest stay plain text.
    expect(new Set(labels)).toEqual(new Set(["Show source 1", "Show source 3"]));
  });

  it("hostile source metadata is shown as text, never as markup", async () => {
    const hostile = source(1, {
      document_title: '<img src=x onerror="alert(1)">Evil title',
      section_title: "<script>alert(1)</script>",
      section: "1",
      control_id: 'AC-2"><svg onload=alert(1)>',
    });
    mockApi({
      query: () =>
        jsonResponse(answerFixture({ answer: "Claim [1].", citations: [hostile], retrieved_evidence: [hostile] }), 200,
          quotaHeaders(4)),
    });
    const user = await renderPage();
    await ask(user);
    await screen.findByRole("region", { name: "Answer" });
    // (The page's own lucide icons are <svg> elements; none may carry an event handler.)
    expect(document.querySelector("img[onerror], svg[onload], script")).toBeNull();
    expect(screen.getAllByText(/Evil title/).length).toBeGreaterThan(0);
  });
});
