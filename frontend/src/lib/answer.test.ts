import { describe, expect, it } from "vitest";

import { ABSTENTION_SENTENCE, citedIds, formatPages, isAbstention, parseAnswer, parseInline } from "./answer";

describe("parseInline", () => {
  it("splits text and single or grouped citation markers", () => {
    expect(parseInline("Account types [1] and managers [2, 4].")).toEqual([
      { type: "text", text: "Account types " },
      { type: "cite", ids: [1], raw: "[1]" },
      { type: "text", text: " and managers " },
      { type: "cite", ids: [2, 4], raw: "[2, 4]" },
      { type: "text", text: "." },
    ]);
  });

  it("parses **bold** spans, including citations inside them", () => {
    expect(parseInline("**AAL2** requires two factors [1]")).toEqual([
      { type: "bold", children: [{ type: "text", text: "AAL2" }] },
      { type: "text", text: " requires two factors " },
      { type: "cite", ids: [1], raw: "[1]" },
    ]);
  });

  it("keeps HTML and markdown links as literal text (never markup, never links)", () => {
    const text = '<img src=x onerror="alert(1)"> [click](javascript:alert(1)) [SP 800-63B]';
    expect(parseInline(text)).toEqual([{ type: "text", text }]);
  });
});

describe("parseAnswer", () => {
  it("builds paragraphs and bullet / numbered lists", () => {
    const blocks = parseAnswer("Intro line one\nline two [1].\n\n* first [2]\n- second\n\n1. alpha\n2. beta\nOutro.");
    expect(blocks.map((block) => block.type)).toEqual(["paragraph", "list", "list", "paragraph"]);
    expect(blocks[1]).toMatchObject({ type: "list", ordered: false });
    expect(blocks[2]).toMatchObject({ type: "list", ordered: true });
    // Two lines of one paragraph are joined with a space.
    expect(blocks[0]).toMatchObject({
      content: [{ type: "text", text: "Intro line one line two " }, expect.anything(), expect.anything()],
    });
  });

  /** Short form of the lists in an answer: "ol@2x1" = numbered, starts at 2, one item. */
  const lists = (answer: string) =>
    parseAnswer(answer).flatMap((block) =>
      block.type === "list" ? [`${block.ordered ? "ol" : "ul"}@${block.start}x${block.items.length}`] : [],
    );

  it.each([
    ["blank lines between items", "1. Prepare\n\n2. Detect\n\n3. Recover", ["ol@1x3"]],
    ["nested bullets", "1. Prepare\n   - plan\n   - train\n2. Detect\n   - log\n3. Recover", ["ol@1x1", "ul@1x2", "ol@2x1", "ul@1x1", "ol@3x1"]],
    ["a paragraph in between", "1. Prepare\n\nSome text.\n\n2. Detect", ["ol@1x1", "ol@2x1"]],
    ["a list that does not start at 1", "4. Contain\n5. Eradicate", ["ol@4x2"]],
    ["a skipped number", "1. One\n3. Three", ["ol@1x1", "ol@3x1"]],
    ["two separate lists", "1. A\n2. B\n\n1. C", ["ol@1x2", "ol@1x1"]],
    ["markdown that repeats 1.", "1. A\n1. B\n1. C", ["ol@1x3"]],
    ["bullets with blank lines", "- a\n\n- b", ["ul@1x2"]],
  ])("keeps the numbering: %s", (_case, answer, expected) => {
    expect(lists(answer)).toEqual(expected);
  });
});

describe("citedIds", () => {
  it("returns unique ids in first-appearance order", () => {
    expect(citedIds("a [3] b [1, 3] c [2]")).toEqual([3, 1, 2]);
  });
});

describe("isAbstention", () => {
  it("is true for the backend flag or the frozen sentence anywhere (case/whitespace-insensitive)", () => {
    expect(isAbstention("anything", true)).toBe(true);
    expect(isAbstention(ABSTENTION_SENTENCE, false)).toBe(true);
    expect(isAbstention(`${ABSTENTION_SENTENCE} The title is listed [1].`, false)).toBe(true);
    expect(isAbstention("i could not establish that from the retrieved\nNIST/CISA evidence", false)).toBe(true);
    expect(isAbstention("Implement an incident handling capability [1].", false)).toBe(false);
  });
});

describe("formatPages", () => {
  it("formats single pages and ranges", () => {
    expect(formatPages({ page_number: 179, page_end: null })).toBe("p. 179");
    expect(formatPages({ page_number: 179, page_end: 179 })).toBe("p. 179");
    expect(formatPages({ page_number: 46, page_end: 47 })).toBe("pp. 46–47");
  });
});
