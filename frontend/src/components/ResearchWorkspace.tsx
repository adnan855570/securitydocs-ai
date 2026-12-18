"use client";
// "use client": this component runs in the browser (it has state and event handlers).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ApiError, getCorpus, getQuota, MAX_QUESTION_CHARS, queryRag } from "@/lib/api";
import type { CorpusDocument, QuotaInfo, RAGAnswer } from "@/lib/api";
import { useReducedMotion } from "@/lib/useReducedMotion";

import { AnswerView, ErrorNotice, LoadingState } from "./Answer";
import { Footer, Header } from "./Chrome";
import { ExampleQuestions, QueryComposer, QuotaIndicator } from "./Composer";
import { CorpusPanel, MethodologyPanel } from "./InfoSections";
import { CitedSources, RetrievedEvidence } from "./Sources";

/** How long a source card stays highlighted after its citation is clicked (ms). */
const HIGHLIGHT_MS = 600;

/** Shortest time between two automatic quota refreshes (ms): tab switching must not flood the API. */
const QUOTA_REFRESH_MIN_MS = 10_000;
/** setTimeout cannot wait longer than this (a 32-bit number of ms, about 24 days). */
const MAX_TIMER_MS = 2_147_483_647;

// The request lifecycle as a discriminated union: exactly one phase at a time.
type Phase =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; answer: RAGAnswer }
  | { status: "error"; error: ApiError };

/** The whole research page: composer, answer, sources, corpus and methodology. */
export function ResearchWorkspace() {
  // useState: a value React remembers between renders; setX re-renders with the new value.
  const [question, setQuestion] = useState("");
  const [phase, setPhase] = useState<Phase>({ status: "idle" });
  const [quota, setQuota] = useState<QuotaInfo | null>(null);
  const [corpus, setCorpus] = useState<CorpusDocument[] | null | undefined>(undefined);
  const [highlightedId, setHighlightedId] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState("");

  // useRef: a mutable box that survives renders WITHOUT causing one. inFlight
  // blocks a second submit even before React has re-rendered the disabled button
  // (e.g. a fast double click or Enter pressed twice).
  const inFlight = useRef(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const highlightTimer = useRef<number | undefined>(undefined);
  // Counts quota updates. A reply that belongs to an older number is outdated and ignored.
  const quotaVersion = useRef(0);
  const lastQuotaRefresh = useRef(0); // when the last refresh started (ms since 1970)
  const reducedMotion = useReducedMotion();

  /** Show a quota the backend reported. It also makes every refresh that is still running outdated. */
  const applyQuota = useCallback((next: QuotaInfo) => {
    quotaVersion.current += 1;
    // Some responses omit the window length: keep the one we already know.
    setQuota((previous) => ({ ...next, windowSeconds: next.windowSeconds ?? previous?.windowSeconds }));
  }, []);

  /** Ask the backend for the current quota (free: reading it never consumes a query). */
  const refreshQuota = useCallback(async () => {
    // A running question reports the quota itself; a parallel answer could be older.
    if (inFlight.current) return;
    lastQuotaRefresh.current = Date.now();
    quotaVersion.current += 1;
    const version = quotaVersion.current;
    const value = await getQuota();
    // null = unavailable: keep what is shown. The backend still enforces the limit.
    if (value && version === quotaVersion.current) applyQuota(value);
  }, [applyQuota]);

  // useEffect runs after the first render: load quota + corpus.
  useEffect(() => {
    let active = true; // ignore results if the component unmounted meanwhile
    void refreshQuota();
    void getCorpus().then((documents) => {
      if (active) setCorpus(documents);
    });
    return () => {
      active = false;
      quotaVersion.current += 1; // a refresh that is still running is now outdated
      window.clearTimeout(highlightTimer.current);
    };
  }, [refreshQuota]);

  // The visitor comes back to this tab: the window may have moved on, or another tab
  // may have used queries. Browsers fire both events, the time check lets one through.
  useEffect(() => {
    const onReturn = () => {
      if (document.visibilityState === "hidden") return;
      if (Date.now() - lastQuotaRefresh.current < QUOTA_REFRESH_MIN_MS) return;
      void refreshQuota();
    };
    window.addEventListener("focus", onReturn);
    document.addEventListener("visibilitychange", onReturn);
    return () => {
      window.removeEventListener("focus", onReturn);
      document.removeEventListener("visibilitychange", onReturn);
    };
  }, [refreshQuota]);

  // A query slot becomes free at the reported reset time: ask once, shortly after it.
  // The minimum wait prevents a loop if the backend keeps reporting "in 1 second".
  useEffect(() => {
    if (!quota || quota.resetAfterSeconds === null) return;
    const wait = Math.max((quota.resetAfterSeconds + 1) * 1000, QUOTA_REFRESH_MIN_MS);
    const timer = window.setTimeout(() => void refreshQuota(), Math.min(wait, MAX_TIMER_MS));
    // Every new quota replaces the old timer, so at most one is ever waiting.
    return () => window.clearTimeout(timer);
  }, [quota, refreshQuota]);

  const busy = phase.status === "loading";
  // The backend is authoritative: only its numbers can mark the quota as used up.
  const exhausted = quota !== null && quota.remaining <= 0;

  /** Send the question once. Never retried automatically (each query costs money and quota). */
  const submit = useCallback(async () => {
    const trimmed = question.trim();
    if (inFlight.current || !trimmed || trimmed.length > MAX_QUESTION_CHARS || exhausted) return;
    inFlight.current = true;
    quotaVersion.current += 1; // a refresh started before this question must not overwrite its result
    let quotaUnknown = false; // true when the request failed without telling us the quota
    setPhase({ status: "loading" });
    setAnnouncement("Searching the standards corpus.");
    try {
      // `await` waits for the backend; the UI stays responsive meanwhile.
      const result = await queryRag(trimmed);
      if (result.quota) applyQuota(result.quota);
      setPhase({ status: "success", answer: result.answer });
      const cut = result.answer.finish_reason === "length" ? " The answer was cut short." : "";
      setAnnouncement(`Answer ready with ${result.answer.citations.length} cited sources.${cut}`);
    } catch (caught) {
      // Anything unexpected is shown as a generic server error, never raw.
      const error = caught instanceof ApiError ? caught : new ApiError("server", null);
      if (error.quota) applyQuota(error.quota);
      // A timeout or lost connection may still have used a query. A question refused as
      // invalid never does, so there is nothing to refresh.
      quotaUnknown = !error.quota && error.kind !== "validation";
      setPhase({ status: "error", error });
      setAnnouncement("The question could not be answered.");
    } finally {
      inFlight.current = false;
    }
    if (quotaUnknown) void refreshQuota();
  }, [question, exhausted, applyQuota, refreshQuota]);

  /** Example click: fill the composer and focus it. It does NOT send anything. */
  const selectExample = useCallback((example: string) => {
    setQuestion(example);
    textareaRef.current?.focus();
  }, []);

  /** Citation click: scroll to the matching source card, focus it, highlight briefly. */
  const showSource = useCallback(
    (id: number) => {
      const card = document.getElementById(`source-${id}`);
      if (!card) return;
      card.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "nearest" });
      card.focus({ preventScroll: true });
      setHighlightedId(id);
      window.clearTimeout(highlightTimer.current);
      highlightTimer.current = window.setTimeout(() => setHighlightedId(null), HIGHLIGHT_MS);
    },
    [reducedMotion],
  );

  const answer = phase.status === "success" ? phase.answer : null;
  // useMemo: recompute the Set only when the answer changes.
  const citedIds = useMemo(() => new Set(answer?.citations.map((source) => source.source_id) ?? []), [answer]);

  return (
    <div id="top" className="flex min-h-screen flex-col">
      <a
        href="#question"
        className="sr-only z-50 rounded-md bg-accent px-3 py-2 text-sm text-white focus:not-sr-only focus:fixed focus:left-4 focus:top-3"
      >
        Skip to the question box
      </a>
      <Header />

      <main className="flex-1">
        <section className="mx-auto max-w-3xl px-4 pb-10 pt-12 sm:px-6 sm:pt-20">
          <p className="inline-flex items-center gap-2 rounded-full border border-line bg-canvas-2 px-3 py-1 text-xs text-ink-2">
            <span className="h-1.5 w-1.5 rounded-full bg-success" aria-hidden="true" />
            Grounded in NIST + CISA · 5 source documents
          </p>
          <h1 className="mt-5 text-3xl font-semibold tracking-tight text-ink sm:text-4xl">
            Search cybersecurity standards with evidence.
          </h1>
          <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-ink-2">
            Ask questions across NIST and CISA guidance and receive grounded answers with page-level citations.
          </p>

          <div className="mt-8">
            <QueryComposer
              value={question}
              onChange={setQuestion}
              onSubmit={() => void submit()}
              busy={busy}
              exhausted={exhausted}
              textareaRef={textareaRef}
            />
            <QuotaIndicator quota={quota} />
          </div>

          {phase.status === "idle" && <ExampleQuestions onSelect={selectExample} disabled={exhausted} />}
        </section>

        {/* Screen-reader-only live region: announces state changes politely. */}
        <p className="sr-only" aria-live="polite">
          {announcement}
        </p>

        {phase.status !== "idle" && (
          <section aria-label="Results" className="mx-auto max-w-6xl px-4 pb-16 sm:px-6">
            {phase.status === "loading" && <LoadingState />}
            {phase.status === "error" && (
              <div className="mx-auto max-w-3xl">
                <ErrorNotice error={phase.error} quota={quota} />
              </div>
            )}
            {answer && (
              <div className="grid gap-8 border-t border-line pt-8 lg:grid-cols-[minmax(0,1fr)_360px] lg:gap-10">
                <AnswerView answer={answer} onCite={showSource} />
                <aside className="flex flex-col gap-4 lg:sticky lg:top-20 lg:self-start" aria-label="Sources">
                  <CitedSources citations={answer.citations} highlightedId={highlightedId} />
                  <RetrievedEvidence evidence={answer.retrieved_evidence} citedIds={citedIds} />
                </aside>
              </div>
            )}
          </section>
        )}

        <div className="mx-auto flex max-w-6xl flex-col gap-12 border-t border-line px-4 py-12 sm:px-6">
          <CorpusPanel documents={corpus} />
          <MethodologyPanel />
        </div>
      </main>

      <Footer />
    </div>
  );
}
