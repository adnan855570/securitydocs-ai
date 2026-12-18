"""Reciprocal Rank Fusion (RRF): merge several ranked lists into one (Step 9).

Why ranks, not scores? Dense cosine scores (~0.3-0.9) and BM25 scores
(~0-40+) live on unrelated scales; adding them would let whichever scale is
bigger dominate. RRF only looks at each item's RANK in each list:

    RRF(d) = sum over lists L containing d of  1 / (k + rank_L(d))

- An item ranked #1 in a list gets 1/(k+1); #10 gets 1/(k+10).
- An item in BOTH lists collects two contributions, so agreement between
  retrievers is rewarded.
- An item in only ONE list still gets that list's contribution (it is not
  dropped), it just can't collect a second one.
- k (the "rank constant") flattens the curve: with k = 60, rank 1 vs rank 2 is
  1/61 vs 1/62, so no single list's top hit can dominate the fused order.
  k = 60 is the value from the original RRF paper (Cormack, Clarke and
  Buettcher, SIGIR 2009), the common default; it is NOT tuned here.

Pure function: no network, deterministic output for the same input.
"""

from collections.abc import Mapping, Sequence
# dataclass: a small class whose __init__ is generated from its fields.
from dataclasses import dataclass

# Standard RRF rank constant (Cormack et al. 2009). Fixed for Step 9.
DEFAULT_RRF_K = 60


# frozen=True: fields can't be changed after creation (immutable result).
@dataclass(frozen=True)
class FusedItem:
    """One item of the fused ranking."""

    item_id: str
    # Sum of 1 / (k + rank) over every list that contains the item.
    score: float
    # {list name: 1-based rank} for the lists that contain this item.
    ranks: dict[str, int]


def reciprocal_rank_fusion(ranked_lists: Mapping[str, Sequence[str]], k: int = DEFAULT_RRF_K) -> list[FusedItem]:
    """Fuse named ranked lists of IDs into one list, best first.

    ranked_lists: e.g. {"dense": ["id3", "id1"], "lexical": ["id1", "id7"]},
        each list ordered best first.
    k: Rank constant (>= 0); larger values make rank differences matter less.

    Ties (equal fused score) are broken deterministically: first by the item's
    best single rank (a #1 somewhere beats two #5s with the same sum), then by
    ID alphabetically, which is arbitrary but always the same.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be >= 0, got {k}")

    # item ID -> {list name: rank}. Collecting ranks first merges duplicates:
    # an item found by both retrievers ends up as ONE entry with two ranks.
    ranks_by_item: dict[str, dict[str, int]] = {}
    # .items() yields (name, list) pairs, e.g. ("dense", [...]).
    for list_name, item_ids in ranked_lists.items():
        for rank, item_id in enumerate(item_ids, start=1):
            item_ranks = ranks_by_item.setdefault(item_id, {})
            # A retriever should not repeat an item; if it does, keep its BEST
            # (first) rank so the item isn't counted twice from one list.
            if list_name not in item_ranks:
                item_ranks[list_name] = rank

    fused = [
        FusedItem(
            item_id=item_id,
            # One 1 / (k + rank) term per list that contains the item.
            score=sum(1 / (k + rank) for rank in ranks.values()),
            ranks=ranks,
        )
        for item_id, ranks in ranks_by_item.items()
    ]
    # Sort key tuple: highest score first (-score), then best single rank,
    # then ID. Tuples compare element by element, so later parts only break ties.
    return sorted(fused, key=lambda item: (-item.score, min(item.ranks.values()), item.item_id))
