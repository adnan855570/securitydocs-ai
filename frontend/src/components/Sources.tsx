import { ChevronRight, FileText } from "lucide-react";

import type { SourceReference } from "@/lib/api";
import { formatPages } from "@/lib/answer";

/** The control line, built ONLY from backend fields, e.g. "IR-4 — INCIDENT HANDLING". */
function controlLabel(source: SourceReference): string | null {
  const id = source.control_enhancement ?? source.control_id;
  if (!id) return null;
  return source.control_title ? `${id} — ${source.control_title}` : id;
}

function sectionLabel(source: SourceReference): string | null {
  if (!source.section) return null;
  return source.section_title ? `Section ${source.section} · ${source.section_title}` : `Section ${source.section}`;
}

function csfLabel(source: SourceReference): string | null {
  return source.csf_category ?? source.csf_function ?? null;
}

interface SourceCardProps {
  source: SourceReference;
  /** Briefly highlighted after its citation chip was clicked. */
  highlighted: boolean;
}

/** One cited source. The id lets citation chips scroll to and focus it. */
export function SourceCard({ source, highlighted }: SourceCardProps) {
  const control = controlLabel(source);
  const section = sectionLabel(source);
  const csf = csfLabel(source);
  return (
    <article
      id={`source-${source.source_id}`}
      // tabIndex -1: focusable from code (citation click), but not a Tab stop.
      tabIndex={-1}
      aria-label={`Source ${source.source_id}: ${source.document_title}`}
      data-highlighted={highlighted ? "true" : undefined}
      className={`animate-appear scroll-mt-24 rounded-lg border border-line bg-surface p-4 transition-colors duration-[var(--dur-panel)] ${
        highlighted ? "source-highlight" : ""
      }`}
    >
      <div className="flex items-start gap-3">
        <span className="mt-0.5 flex h-6 min-w-6 shrink-0 items-center justify-center rounded bg-accent-soft px-1 font-mono text-xs text-accent">
          {source.source_id}
        </span>
        <div className="min-w-0 flex-1">
          <p className="flex items-start gap-1.5 text-sm font-medium leading-snug text-ink">
            <FileText className="mt-0.5 h-3.5 w-3.5 shrink-0 text-ink-3" aria-hidden="true" />
            <span>{source.document_title}</span>
          </p>
          {control && <p className="mt-1.5 break-words font-mono text-[12.5px] text-ink-2">{control}</p>}
          {csf && <p className="mt-1.5 break-words font-mono text-[12.5px] text-ink-2">{csf}</p>}
          {section && <p className="mt-1.5 break-words text-[13px] text-ink-2">{section}</p>}
          <p className="mt-2 font-mono text-xs text-ink-3">{formatPages(source)}</p>
        </div>
      </div>
    </article>
  );
}

interface CitedSourcesProps {
  citations: SourceReference[];
  highlightedId: number | null;
}

/** Only the sources the answer actually cites, in order of first citation. */
export function CitedSources({ citations, highlightedId }: CitedSourcesProps) {
  return (
    <section aria-labelledby="cited-heading">
      <div className="flex items-baseline justify-between">
        <h2 id="cited-heading" className="text-xs font-medium uppercase tracking-[0.08em] text-ink-3">
          Cited sources
        </h2>
        <span className="font-mono text-xs text-ink-3">{citations.length}</span>
      </div>
      {citations.length === 0 ? (
        <p className="mt-3 text-sm text-ink-3">No sources were cited.</p>
      ) : (
        <div className="mt-3 flex flex-col gap-3">
          {citations.map((source) => (
            <SourceCard key={source.source_id} source={source} highlighted={highlightedId === source.source_id} />
          ))}
        </div>
      )}
    </section>
  );
}

interface RetrievedEvidenceProps {
  evidence: SourceReference[];
  citedIds: Set<number>;
}

/**
 * Everything the model was GIVEN (the reranked top 5), collapsed by default.
 * Kept separate on purpose: retrieved evidence is not the same as cited support.
 */
export function RetrievedEvidence({ evidence, citedIds }: RetrievedEvidenceProps) {
  return (
    <details className="group rounded-lg border border-line bg-canvas-2">
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-lg px-4 py-3 text-sm text-ink-2 transition-colors duration-[var(--dur-hover)] hover:text-ink [&::-webkit-details-marker]:hidden">
        <ChevronRight
          className="h-4 w-4 text-ink-3 transition-transform duration-[var(--dur-panel)] group-open:rotate-90"
          aria-hidden="true"
        />
        Retrieved evidence
        <span className="font-mono text-xs text-ink-3">({evidence.length})</span>
      </summary>
      <div className="border-t border-line px-4 py-3">
        <p className="text-xs leading-relaxed text-ink-3">
          All passages given to the model, in reranked order. Retrieved does not mean cited.
        </p>
        <ol className="mt-3 flex flex-col gap-2">
          {evidence.map((source) => {
            const cited = citedIds.has(source.source_id);
            const control = controlLabel(source) ?? csfLabel(source) ?? sectionLabel(source);
            return (
              <li key={source.source_id} className="flex items-start gap-3 text-[13px]">
                <span className="mt-0.5 font-mono text-xs text-ink-3">{source.source_id}</span>
                <div className="min-w-0 flex-1">
                  <p className="text-ink-2">{source.document_title}</p>
                  <p className="mt-0.5 break-words font-mono text-[11.5px] text-ink-3">
                    {formatPages(source)}
                    {control ? ` · ${control}` : ""}
                  </p>
                </div>
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 text-[11px] ${
                    cited ? "bg-accent-soft text-accent" : "border border-line text-ink-3"
                  }`}
                >
                  {cited ? "Cited" : "Not cited"}
                </span>
              </li>
            );
          })}
        </ol>
      </div>
    </details>
  );
}
