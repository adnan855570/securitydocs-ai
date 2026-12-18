/**
 * Turn the model's plain-text answer into a small, SAFE structure for React.
 *
 * Security: the answer is untrusted model output. We never treat it as HTML or
 * Markdown-with-HTML. We only recognise a tiny subset:
 *   - paragraphs (blank-line separated)
 *   - bullet lists ("- ", "* ", "• ") and numbered lists ("1. ")
 *   - **bold**
 *   - citation markers [3] or [1, 3]
 * Everything else stays literal text, so "<img onerror=...>" or "[x](http://...)"
 * is displayed as characters, never executed and never turned into a link.
 * React escapes text automatically when it renders it.
 */

import type { SourceReference } from "./api";

/** The frozen Step 11 sentence the model must use when it cannot answer. */
export const ABSTENTION_SENTENCE = "I could not establish that from the retrieved NIST/CISA evidence.";

// A discriminated union: the `type` field tells TypeScript which other fields exist.
export type InlineToken =
  | { type: "text"; text: string }
  | { type: "bold"; children: InlineToken[] }
  | { type: "cite"; ids: number[]; raw: string };

export type Block =
  | { type: "paragraph"; content: InlineToken[] }
  // `start` is the number of the first item (always 1 for bullet lists).
  | { type: "list"; ordered: boolean; start: number; items: InlineToken[][] };

// Same marker grammar as the backend (app/generation/citations.py): [3] or [1, 3].
const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
const BOLD = /\*\*(.+?)\*\*/g;
const BULLET = /^\s*(?:[-*•])\s+(.*)$/;
// Group 1 = the number the model wrote, group 2 = the text of the item.
const NUMBERED = /^\s*(\d+)[.)]\s+(.*)$/;

/** Split text into text/citation tokens (citations never nest). */
function tokenizeCitations(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  let last = 0;
  // matchAll walks every regex match together with its index in the string.
  for (const match of text.matchAll(CITATION)) {
    const start = match.index ?? 0;
    if (start > last) tokens.push({ type: "text", text: text.slice(last, start) });
    const ids = match[1].split(",").map((part) => Number.parseInt(part.trim(), 10));
    tokens.push({ type: "cite", ids, raw: match[0] });
    last = start + match[0].length;
  }
  if (last < text.length) tokens.push({ type: "text", text: text.slice(last) });
  return tokens;
}

/** Inline parsing: **bold** spans first, citation markers inside and outside them. */
export function parseInline(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  let last = 0;
  for (const match of text.matchAll(BOLD)) {
    const start = match.index ?? 0;
    if (start > last) tokens.push(...tokenizeCitations(text.slice(last, start)));
    tokens.push({ type: "bold", children: tokenizeCitations(match[1]) });
    last = start + match[0].length;
  }
  if (last < text.length) tokens.push(...tokenizeCitations(text.slice(last)));
  return tokens;
}

/** Does `number` belong to the numbered list collected so far? */
function continuesCount(list: { start: number; items: string[] }, number: number, afterBlankLine: boolean): boolean {
  if (number === list.start + list.items.length) return true; // 1, 2, 3 ...
  // Markdown also allows every item to be written as "1."; such lines, directly below
  // each other, are one list that counts up.
  return !afterBlankLine && number === list.start;
}

/**
 * Parse the whole answer into paragraphs and lists.
 *
 * Numbered lists keep the model's own numbers (Step 15A.1). A blank line does not end
 * a list, and after an interruption such as a nested bullet list the next numbered
 * item opens a new list that starts at its own number: 1, (bullets), 2 - not 1, 1.
 */
export function parseAnswer(answer: string): Block[] {
  const blocks: Block[] = [];
  let paragraph: string[] = [];
  let list: { ordered: boolean; start: number; items: string[] } | null = null;
  let afterBlankLine = false;

  // Flush helpers close the block being collected and push it.
  const flushParagraph = () => {
    if (paragraph.length) blocks.push({ type: "paragraph", content: parseInline(paragraph.join(" ")) });
    paragraph = [];
  };
  const flushList = () => {
    if (list) {
      blocks.push({ type: "list", ordered: list.ordered, start: list.start, items: list.items.map(parseInline) });
    }
    list = null;
  };

  for (const rawLine of answer.replace(/\r\n/g, "\n").split("\n")) {
    const line = rawLine.trim();
    const bullet = BULLET.exec(rawLine);
    const numbered = bullet ? null : NUMBERED.exec(rawLine);
    const item = bullet ?? numbered;
    if (!line) {
      flushParagraph();
      afterBlankLine = true; // the list stays open: its next item may follow
      continue;
    }
    if (item) {
      flushParagraph();
      const ordered = numbered !== null;
      const number = numbered ? Number.parseInt(numbered[1], 10) : 1;
      // A switch between bullet and numbered items starts a new list, and so does a
      // number that does not continue the count.
      if (list && (list.ordered !== ordered || (ordered && !continuesCount(list, number, afterBlankLine)))) flushList();
      // ??= assigns only when the left side is null/undefined.
      list ??= { ordered, start: number, items: [] };
      list.items.push(numbered ? numbered[2] : item[1]);
    } else {
      flushList();
      paragraph.push(line);
    }
    afterBlankLine = false;
  }
  flushParagraph();
  flushList();
  return blocks;
}

/** All citation numbers in the answer, in first-appearance order, without repeats. */
export function citedIds(answer: string): number[] {
  const seen: number[] = [];
  for (const match of answer.matchAll(CITATION)) {
    for (const part of match[1].split(",")) {
      const id = Number.parseInt(part.trim(), 10);
      if (!seen.includes(id)) seen.push(id);
    }
  }
  return seen;
}

/**
 * True when the system declined to answer: the backend flag OR the frozen
 * sentence anywhere in the text (Step 12 "semantic abstention"; it also catches
 * answers that abstain but still cite related context).
 */
export function isAbstention(answer: string, abstainedFlag: boolean): boolean {
  if (abstainedFlag) return true;
  // Collapse whitespace and compare case-insensitively, without the final period.
  const normalized = answer.split(/\s+/).join(" ").toLowerCase();
  return normalized.includes(ABSTENTION_SENTENCE.slice(0, -1).toLowerCase());
}

/** "p. 179" or "pp. 46–47" from the backend's page fields. */
export function formatPages(source: Pick<SourceReference, "page_number" | "page_end">): string {
  const { page_number: start, page_end: end } = source;
  return end && end !== start ? `pp. ${start}–${end}` : `p. ${start}`;
}
