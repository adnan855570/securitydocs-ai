import { BookOpen, Layers } from "lucide-react";

import type { CorpusDocument } from "@/lib/api";

interface CorpusPanelProps {
  /** undefined = still loading; null = the API could not be reached. */
  documents: CorpusDocument[] | null | undefined;
}

/** The indexed documents, exactly as returned by GET /api/corpus. */
export function CorpusPanel({ documents }: CorpusPanelProps) {
  return (
    <section id="corpus" aria-labelledby="corpus-heading" className="scroll-mt-20">
      <div className="flex items-center gap-2">
        <BookOpen className="h-4 w-4 text-ink-3" aria-hidden="true" />
        <h2 id="corpus-heading" className="text-sm font-semibold text-ink">
          Corpus
        </h2>
      </div>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ink-2">
        Answers come only from these published standards and guidance documents. Nothing else is searched.
      </p>
      {documents === undefined ? (
        <p className="mt-4 text-sm text-ink-3">Loading corpus…</p>
      ) : documents === null ? (
        <p className="mt-4 text-sm text-ink-3">The corpus list is unavailable because the API cannot be reached.</p>
      ) : (
        <ul className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {documents.map((document) => (
            <li key={document.id} className="rounded-lg border border-line bg-surface p-4">
              <span className="rounded border border-line px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-3">
                {document.publisher}
              </span>
              <p className="mt-2 text-sm leading-snug text-ink">{document.title}</p>
              <p className="mt-1 break-all font-mono text-[11px] text-ink-3">{document.file}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

const PIPELINE_STEPS = [
  {
    title: "Hybrid retrieval",
    body: "Each question is matched by meaning (dense vectors) and by exact terms such as control IDs (BM25); the two rankings are fused.",
  },
  {
    title: "Reranking",
    body: "A cross-encoder rereads the top 20 passages together with the question and keeps the 5 most relevant.",
  },
  {
    title: "Grounded answer",
    body: "The model answers only from those 5 passages, cites them by number, and says so when the evidence is insufficient.",
  },
  {
    title: "Verified citations",
    body: "Citation metadata (document, page, section, control) comes from the index, never from the model's own text.",
  },
] as const;

/** How answers are produced and how the system was evaluated (static facts). */
export function MethodologyPanel() {
  return (
    <section id="methodology" aria-labelledby="methodology-heading" className="scroll-mt-20">
      <div className="flex items-center gap-2">
        <Layers className="h-4 w-4 text-ink-3" aria-hidden="true" />
        <h2 id="methodology-heading" className="text-sm font-semibold text-ink">
          Methodology
        </h2>
      </div>
      <ol className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {PIPELINE_STEPS.map((step, index) => (
          <li key={step.title} className="rounded-lg border border-line bg-surface p-4">
            <span className="font-mono text-xs text-ink-3">0{index + 1}</span>
            <p className="mt-1.5 text-sm font-medium text-ink">{step.title}</p>
            <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">{step.body}</p>
          </li>
        ))}
      </ol>
      <p className="mt-4 max-w-3xl text-[13px] leading-relaxed text-ink-3">
        Offline evaluation on 25 benchmark questions and 5 out-of-scope questions: 20 of 25 answers fully correct, 111
        of 115 factual claims supported by the retrieved evidence, and all 5 out-of-scope questions declined. Answers can
        still be incomplete when the relevant passage is not retrieved, so always check the cited source.
      </p>
    </section>
  );
}
