"use client";

import { AlertTriangle, Clock, Info, WifiOff } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import type { ApiError, QuotaInfo, RAGAnswer } from "@/lib/api";
import { ABSTENTION_SENTENCE, isAbstention, parseAnswer, type InlineToken } from "@/lib/answer";
import { describeLimit, formatResetIn } from "@/lib/quota";

// --- Answer --------------------------------------------------------------------------

interface CitationChipProps {
  id: number;
  onSelect: (id: number) => void;
}

/** "[3]" rendered as a small button that jumps to source card 3. */
function CitationChip({ id, onSelect }: CitationChipProps) {
  return (
    <button
      type="button"
      onClick={() => onSelect(id)}
      aria-label={`Show source ${id}`}
      className="mx-[1px] inline-flex h-[18px] min-w-[18px] translate-y-[-1px] items-center justify-center rounded bg-accent-soft px-1 align-middle font-mono text-[11px] leading-none text-accent transition-colors duration-[var(--dur-hover)] hover:bg-accent hover:text-white"
    >
      {id}
    </button>
  );
}

/**
 * Render inline tokens as React elements. Text is passed as a plain string
 * child, so React escapes it: nothing from the model can become HTML.
 */
function renderInline(tokens: InlineToken[], validIds: Set<number>, onCite: (id: number) => void): ReactNode[] {
  return tokens.map((token, index) => {
    if (token.type === "text") return <span key={index}>{token.text}</span>;
    if (token.type === "bold") {
      return (
        <strong key={index} className="font-semibold text-ink">
          {renderInline(token.children, validIds, onCite)}
        </strong>
      );
    }
    // A citation: one chip per number that refers to a real cited source.
    // An unknown number (never expected: the backend removes invalid ones)
    // stays plain text instead of becoming a broken link.
    return (
      <span key={index} className="whitespace-nowrap">
        {token.ids.map((id) =>
          validIds.has(id) ? <CitationChip key={id} id={id} onSelect={onCite} /> : <span key={id}>[{id}]</span>,
        )}
      </span>
    );
  });
}

interface AnswerViewProps {
  answer: RAGAnswer;
  onCite: (id: number) => void;
}

/** The grounded answer: safe text, inline citation chips, short provenance line. */
export function AnswerView({ answer, onCite }: AnswerViewProps) {
  const abstained = isAbstention(answer.answer, answer.abstained);
  // A "pure" abstention is just the frozen sentence: the notice already says it.
  const pureAbstention = abstained && answer.answer.trim() === ABSTENTION_SENTENCE && answer.citations.length === 0;
  const validIds = new Set(answer.citations.map((source) => source.source_id));
  const blocks = parseAnswer(answer.answer);

  return (
    <section aria-labelledby="answer-heading" className="animate-appear">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="answer-heading" className="text-xs font-medium uppercase tracking-[0.08em] text-ink-3">
          Answer
        </h2>
        <p className="font-mono text-xs text-ink-3">
          {answer.citations.length} cited · {answer.evidence_count} retrieved ·{" "}
          {(answer.latency.total_ms / 1000).toFixed(1)} s
        </p>
      </div>

      {abstained && <AbstentionNotice withContext={!pureAbstention} />}

      {/* "length" = the model hit its output limit and stopped in the middle (Step 15A.1). */}
      {answer.finish_reason === "length" && <TruncationNotice />}

      {!pureAbstention && (
        <div className="mt-4 max-w-[68ch] space-y-4 text-[15px] leading-[1.75] text-ink-2">
          {blocks.map((block, index) =>
            block.type === "paragraph" ? (
              <p key={index}>{renderInline(block.content, validIds, onCite)}</p>
            ) : block.ordered ? (
              // start: the first number the model wrote, so 2 after a nested list stays 2.
              <ol key={index} start={block.start} className="list-decimal space-y-1.5 pl-5 marker:text-ink-3">
                {block.items.map((item, i) => (
                  <li key={i}>{renderInline(item, validIds, onCite)}</li>
                ))}
              </ol>
            ) : (
              <ul key={index} className="list-disc space-y-1.5 pl-5 marker:text-ink-3">
                {block.items.map((item, i) => (
                  <li key={i}>{renderInline(item, validIds, onCite)}</li>
                ))}
              </ul>
            ),
          )}
        </div>
      )}
    </section>
  );
}

/** Warns BEFORE the text that an answer is incomplete, so half a requirement is not read as the whole. */
export function TruncationNotice() {
  return (
    <div role="note" className="mt-4 flex gap-3 rounded-lg border border-warning/40 bg-warning-soft p-4">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warning" aria-hidden="true" />
      <div>
        <p className="text-sm font-medium text-ink">This answer was cut short</p>
        <p className="mt-1 text-sm leading-relaxed text-ink-2">
          It reached the maximum length, so requirements may be missing at the end. Check the cited sources, or ask a
          narrower question.
        </p>
      </div>
    </div>
  );
}

interface AbstentionNoticeProps {
  /** True when the answer also lists related material (abstention + cited context). */
  withContext: boolean;
}

/** Neutral, informative state: the corpus could not establish an answer. Not an error. */
export function AbstentionNotice({ withContext }: AbstentionNoticeProps) {
  return (
    <div role="note" className="mt-4 flex gap-3 rounded-lg border border-line bg-surface p-4">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-info" aria-hidden="true" />
      <div>
        <p className="text-sm font-medium text-ink">Not established from the available corpus</p>
        <p className="mt-1 text-sm leading-relaxed text-ink-2">
          SecurityDocs AI could not establish an answer from the retrieved NIST/CISA evidence. It does not fill gaps
          with outside knowledge.
          {withContext && " The response below only describes related material that was found."}
        </p>
      </div>
    </div>
  );
}

// --- Loading -------------------------------------------------------------------------

/**
 * Honest loading state: one status message and the elapsed time. The backend
 * does not report progress stages, so none are invented.
 */
export function LoadingState() {
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    // Tick once per second; the cleanup stops the timer when loading ends.
    const timer = window.setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);

  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_360px]" aria-busy="true">
      <div>
        <div role="status" className="flex items-center gap-3 text-sm text-ink-2">
          <span className="relative flex h-2 w-2" aria-hidden="true">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-accent opacity-60 motion-reduce:animate-none" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-accent" />
          </span>
          <span>Searching the standards corpus…</span>
          <span className="font-mono text-xs text-ink-3" aria-hidden="true">
            {seconds} s
          </span>
        </div>
        <div className="mt-6 space-y-3" aria-hidden="true">
          <div className="skeleton h-4 w-11/12" />
          <div className="skeleton h-4 w-10/12" />
          <div className="skeleton h-4 w-9/12" />
          <div className="skeleton h-4 w-7/12" />
        </div>
      </div>
      <div className="space-y-3" aria-hidden="true">
        <div className="skeleton h-3 w-24" />
        <div className="skeleton h-24 w-full rounded-lg" />
        <div className="skeleton h-24 w-full rounded-lg" />
      </div>
    </div>
  );
}

// --- Errors --------------------------------------------------------------------------

/** User-facing copy per error category. Never shows server text or internals. */
const ERROR_COPY: Record<ApiError["kind"], { title: string; body: string }> = {
  validation: { title: "Question not accepted", body: "Please enter a question between 1 and 1,000 characters." },
  rate_limited: {
    title: "Query limit reached",
    // Used only when the backend did not report its numbers (see `body` in ErrorNotice).
    body: "The public research demo limits how many queries each visitor can send. The limit protects the demo from abuse.",
  },
  provider: {
    title: "Answer service error",
    body: "The answer generation service returned an error. Please try again in a moment.",
  },
  unavailable: {
    title: "Service temporarily unavailable",
    body: "Document retrieval or answer generation is temporarily unavailable. Please try again later.",
  },
  budget_exhausted: {
    title: "Demo budget reached",
    body: "The public research demo has used its overall query budget for now. Please try again later; your own queries were not used.",
  },
  timeout: { title: "Request timed out", body: "The answer took too long to arrive. Please try again." },
  server: { title: "Something went wrong", body: "An unexpected error occurred while answering. Please try again." },
  network: {
    title: "Cannot reach the SecurityDocs API",
    body: "The research service is not reachable right now. Check your connection or try again later.",
  },
};

interface ErrorNoticeProps {
  error: ApiError;
  quota: QuotaInfo | null;
}

/** A failed request, explained in plain words (role="alert" is announced by screen readers). */
export function ErrorNotice({ error, quota }: ErrorNoticeProps) {
  const copy = ERROR_COPY[error.kind];
  const limited = error.kind === "rate_limited";
  const Icon = limited ? Clock : error.kind === "network" ? WifiOff : AlertTriangle;
  // Accepted requests count even when they fail later (documented backend rule).
  // (Not for the global budget refusal: that request was turned away before it counted.)
  const counted =
    error.kind !== "budget_exhausted" && error.status !== null && error.status >= 500 && error.quota !== null;
  // Prefer the numbers the backend enforces over any fixed text (Step 15A.1).
  const known = quota ?? error.quota;
  const body =
    limited && known
      ? `The public research demo allows ${describeLimit(known)}. The limit protects the demo from abuse.`
      : copy.body;
  const reset = limited ? (error.quota?.resetAfterSeconds ?? quota?.resetAfterSeconds ?? null) : null;

  return (
    <div
      role="alert"
      className={`animate-appear flex gap-3 rounded-lg border p-4 ${
        limited ? "border-warning/40 bg-warning-soft" : "border-danger/40 bg-danger-soft"
      }`}
    >
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${limited ? "text-warning" : "text-danger"}`} aria-hidden="true" />
      <div>
        <p className="text-sm font-medium text-ink">{copy.title}</p>
        <p className="mt-1 text-sm leading-relaxed text-ink-2">{body}</p>
        {reset !== null && <p className="mt-1 text-sm text-ink-2">{formatResetIn(reset)}.</p>}
        {counted && <p className="mt-1 text-xs text-ink-3">This attempt counted toward the demo limit.</p>}
      </div>
    </div>
  );
}
