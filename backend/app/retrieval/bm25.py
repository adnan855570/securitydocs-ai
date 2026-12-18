"""A small, readable Okapi BM25 index (Step 9 lexical retrieval).

Written here instead of adding a dependency (e.g. rank_bm25 + numpy) because
the corpus is tiny (2,922 chunks) and the formula is the thing to learn.

BM25 score of a document d for a query q:

    score(d, q) = sum over query terms t of
                  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

    tf      = how often t occurs in d (more occurrences -> higher, but saturating)
    idf(t)  = ln(1 + (N - df + 0.5) / (df + 0.5))
              N = number of documents, df = documents containing t.
              Rare terms (like "ia-2(1)") weigh much more than common ones.
    k1      = how fast repeated occurrences stop adding score (saturation)
    b       = how strongly long documents are penalised (length normalisation)

k1 = 1.2 and b = 0.75 are the Lucene / Elasticsearch defaults; this IDF form
(also Lucene's) is never negative, even for a term in every document.
"""

import math
# Counter counts items: Counter(["a", "b", "a"]) -> {"a": 2, "b": 1}.
from collections import Counter
from collections.abc import Sequence

from app.retrieval.tokenizer import tokenize

# Standard BM25 parameters (Lucene defaults), fixed for Step 9: not tuned.
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class BM25Index:
    """An inverted index over a list of texts, searchable with BM25.

    Documents are referred to by their POSITION in the input list (0, 1, 2...),
    so the caller keeps its own list of chunks and maps positions back.
    """

    def __init__(self, texts: Sequence[str], k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        if not texts:
            raise ValueError("BM25Index needs at least one document")
        self.k1 = k1
        self.b = b
        self.document_count = len(texts)

        # Tokenize every document once, up front (the expensive part).
        token_lists = [tokenize(text) for text in texts]
        # Document lengths in tokens; used for length normalisation.
        self.document_lengths = [len(tokens) for tokens in token_lists]
        # max(..., 1) avoids dividing by zero if every document were empty.
        self.average_length = max(sum(self.document_lengths) / self.document_count, 1)

        # Inverted index: term -> {document position: term frequency}.
        # It lets a query visit only documents that contain its terms,
        # instead of scoring all 2,922 documents for every term.
        self.postings: dict[str, dict[int, int]] = {}
        # enumerate gives (position, tokens) pairs: 0, 1, 2...
        for position, tokens in enumerate(token_lists):
            for term, frequency in Counter(tokens).items():
                # setdefault returns the term's dict, creating {} the first time.
                self.postings.setdefault(term, {})[position] = frequency

    def idf(self, term: str) -> float:
        """Inverse document frequency: high for rare terms, near 0 for very common ones."""
        # Number of documents containing the term (0 if never seen).
        df = len(self.postings.get(term, {}))
        return math.log(1 + (self.document_count - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score of every document sharing at least one term with the query.

        Returns {document position: score}; documents with no shared term are
        absent (they have no lexical evidence at all, not a score of 0).
        """
        scores: dict[int, float] = {}
        # Each query token adds its contribution; a repeated query word counts
        # again (same convention as rank_bm25).
        for term in tokenize(query):
            postings = self.postings.get(term)
            if not postings:
                continue  # term absent from the corpus: contributes nothing
            idf = self.idf(term)
            for position, tf in postings.items():
                # Length normalisation: > 1 for longer-than-average documents,
                # which makes the same tf worth a little less.
                length_norm = 1 - self.b + self.b * self.document_lengths[position] / self.average_length
                contribution = idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
                # dict.get(key, 0.0) starts a document's score at 0 the first time.
                scores[position] = scores.get(position, 0.0) + contribution
        return scores

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """The top_k (position, score) pairs, best first.

        Ties are broken by position (corpus order), so results are deterministic.
        """
        # sorted() with a key: -score puts high scores first; position breaks ties.
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]
