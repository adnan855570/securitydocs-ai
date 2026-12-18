import { ShieldCheck } from "lucide-react";

/** Top bar: product mark on the left, two in-page links on the right. */
export function Header() {
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-canvas/85 backdrop-blur supports-[backdrop-filter]:bg-canvas/70">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
        <a href="#top" className="flex items-center gap-2.5 rounded-md text-ink" aria-label="SecurityDocs AI home">
          <span className="flex h-7 w-7 items-center justify-center rounded-md border border-line-strong bg-surface-2">
            <ShieldCheck className="h-4 w-4 text-accent" aria-hidden="true" />
          </span>
          <span className="text-[15px] font-semibold tracking-tight">SecurityDocs AI</span>
          <span className="hidden rounded border border-line px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-3 sm:inline">
            NIST · CISA
          </span>
        </a>
        <nav aria-label="Page sections" className="ml-3 flex items-center gap-0.5 text-[13px] sm:gap-1 sm:text-sm">
          <a
            href="#corpus"
            className="rounded-md px-2 py-1.5 text-ink-2 transition-colors duration-[var(--dur-hover)] hover:bg-surface hover:text-ink sm:px-2.5"
          >
            Corpus
          </a>
          <a
            href="#methodology"
            className="rounded-md px-2 py-1.5 text-ink-2 transition-colors duration-[var(--dur-hover)] hover:bg-surface hover:text-ink sm:px-2.5"
          >
            Methodology
          </a>
        </nav>
      </div>
    </header>
  );
}

/** Bottom disclaimer: answers must be checked against the cited sources. */
export function Footer() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-6 text-xs leading-relaxed text-ink-3 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p className="max-w-2xl">
          Answers are generated from the indexed NIST/CISA corpus and should be verified against the cited source
          material.
        </p>
        <p className="font-mono">Public research demo</p>
      </div>
    </footer>
  );
}
