"use client";

import { ArrowRight, Loader2 } from "lucide-react";
import type { KeyboardEvent, RefObject } from "react";

import { MAX_QUESTION_CHARS, type QuotaInfo } from "@/lib/api";
import { formatResetIn, quotaPolicyText } from "@/lib/quota";

/** Show the character counter once the question gets this long. */
const COUNTER_THRESHOLD = 800;

/** Questions known to work well with the frozen pipeline (Step 12). */
export const EXAMPLE_QUESTIONS = [
  "What does control IR-4 Incident Handling require?",
  "Should organizations force users to change their passwords periodically?",
  "What are the five pillars of the CISA Zero Trust Maturity Model?",
  "What are the three Authentication Assurance Levels in SP 800-63B?",
] as const; // `as const`: a read-only tuple of exact string values

// Props = the inputs a component receives from its parent.
interface QueryComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  /** A request is in flight: block typing-submit and show a spinner. */
  busy: boolean;
  /** The backend reported no remaining quota. */
  exhausted: boolean;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
}

/** The question box: Enter submits, Shift+Enter adds a new line. */
export function QueryComposer({ value, onChange, onSubmit, busy, exhausted, textareaRef }: QueryComposerProps) {
  const length = value.length;
  const empty = value.trim().length === 0;
  const canSubmit = !empty && !busy && !exhausted && length <= MAX_QUESTION_CHARS;

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // isComposing: the user is mid-way through an IME composition (e.g. Japanese input).
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault(); // no newline
      if (canSubmit) onSubmit();
    }
  }

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault(); // stop the browser from reloading the page
        if (canSubmit) onSubmit();
      }}
      className="group rounded-xl border border-line-strong bg-surface shadow-[0_1px_0_0_rgba(255,255,255,0.03)_inset] transition-colors duration-[var(--dur-hover)] focus-within:border-accent"
    >
      <label htmlFor="question" className="sr-only">
        Research question
      </label>
      <textarea
        id="question"
        ref={textareaRef}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        maxLength={MAX_QUESTION_CHARS}
        rows={3}
        disabled={exhausted}
        placeholder="Ask about a NIST control, authentication requirement, incident response guidance…"
        aria-describedby="composer-hint"
        className="block w-full resize-none bg-transparent px-4 pt-4 pb-2 text-[15px] leading-relaxed text-ink placeholder:text-ink-3 focus:outline-none focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-60"
      />
      <div className="flex items-center justify-between gap-3 px-3 pb-3 pl-4">
        <p id="composer-hint" className="text-xs text-ink-3">
          <span className="hidden sm:inline">Enter to ask · Shift+Enter for a new line</span>
          <span className="sm:hidden">Answers cite NIST and CISA sources</span>
        </p>
        <div className="flex items-center gap-3">
          {length >= COUNTER_THRESHOLD && (
            <span
              className={`font-mono text-xs ${length >= MAX_QUESTION_CHARS ? "text-warning" : "text-ink-3"}`}
              aria-live="polite"
            >
              {length} / {MAX_QUESTION_CHARS}
            </span>
          )}
          <button
            type="submit"
            disabled={!canSubmit}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-accent px-3.5 text-sm font-medium text-white transition-colors duration-[var(--dur-hover)] hover:bg-accent-hover disabled:cursor-not-allowed disabled:bg-surface-2 disabled:text-ink-3"
          >
            {busy ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                Searching
              </>
            ) : (
              <>
                Ask
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </>
            )}
          </button>
        </div>
      </div>
    </form>
  );
}

interface ExampleQuestionsProps {
  onSelect: (question: string) => void;
  disabled: boolean;
}

/** Clickable examples. A click FILLS the composer; it never spends a query by itself. */
export function ExampleQuestions({ onSelect, disabled }: ExampleQuestionsProps) {
  return (
    <div className="mt-6">
      <h2 className="text-xs font-medium uppercase tracking-[0.08em] text-ink-3">Example questions</h2>
      <ul className="mt-3 flex flex-wrap gap-2">
        {EXAMPLE_QUESTIONS.map((question) => (
          <li key={question}>
            <button
              type="button"
              onClick={() => onSelect(question)}
              disabled={disabled}
              className="rounded-lg border border-line bg-canvas-2 px-3 py-1.5 text-left text-[13px] text-ink-2 transition-colors duration-[var(--dur-hover)] hover:border-line-strong hover:bg-surface hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
            >
              {question}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

interface QuotaIndicatorProps {
  quota: QuotaInfo | null;
}

/**
 * "N of LIMIT queries remaining" + "Resets in Xh Ym" (only when the backend reported a
 * reset time) + the rolling-window policy. Display only: the backend enforces it.
 */
export function QuotaIndicator({ quota }: QuotaIndicatorProps) {
  // Tone: green while plenty is left, amber for the last query, red when none remain.
  const tone =
    quota === null ? "bg-ink-3" : quota.remaining === 0 ? "bg-danger" : quota.remaining === 1 ? "bg-warning" : "bg-success";
  return (
    <div className="mt-3 flex flex-col gap-1 text-xs text-ink-3 sm:flex-row sm:items-center sm:gap-3" role="status">
      {quota && (
        <span className="flex items-center gap-2 text-ink-2">
          <span className={`h-1.5 w-1.5 rounded-full ${tone}`} aria-hidden="true" />
          {/* One text node, so screen readers read it as one phrase. */}
          <span className="tabular-nums">{`${quota.remaining} of ${quota.limit} queries remaining`}</span>
          {quota.resetAfterSeconds !== null && quota.remaining < quota.limit && (
            <span className="text-ink-3">· {formatResetIn(quota.resetAfterSeconds)}</span>
          )}
        </span>
      )}
      <span>{quotaPolicyText(quota)}</span>
    </div>
  );
}
