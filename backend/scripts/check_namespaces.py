"""Print the vector count of each experiment namespace (read-only, Step 9).

USES the Pinecone API (index stats only: nothing is embedded, written or
re-indexed). Use it to confirm the historical namespaces are intact.

Run from the backend/ folder:

  python -m scripts.check_namespaces
"""

from app.core.config import settings
from app.vectorstore.pinecone_store import (
    VectorStoreError,
    connect_index,
    get_namespace_vector_count,
    get_pinecone_client,
)

# Counts recorded when each namespace was indexed.
EXPECTED_COUNTS = {
    "baseline-v1": 3246,
    "cleaned-v1": 2645,
    "structured-v1": 2922,
}


def main() -> None:
    """Compare each namespace's live vector count with its recorded count."""
    try:
        # connect_index never creates anything, so this script stays strictly read-only.
        index = connect_index(get_pinecone_client())
        # Dict comprehension: namespace -> live count.
        counts = {name: get_namespace_vector_count(index, name) for name in EXPECTED_COUNTS}
    except VectorStoreError as exc:
        raise SystemExit(f"Could not read index stats: {exc}") from exc

    print(f"Index: {settings.pinecone_index}")
    all_ok = True
    for name, expected in EXPECTED_COUNTS.items():
        status = "OK" if counts[name] == expected else "MISMATCH"
        all_ok = all_ok and status == "OK"
        print(f"  {name:<14} {counts[name]:>5} vectors (expected {expected}) {status}")
    if not all_ok:
        raise SystemExit("A namespace does not have its recorded vector count")


if __name__ == "__main__":
    main()
