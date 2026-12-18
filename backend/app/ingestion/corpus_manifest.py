"""The exact source documents of the production corpus (Step 15A.1).

The PDFs are not stored in Git. This file records WHICH five files the corpus
was built from, so a missing or different document is noticed immediately
instead of silently producing a smaller or different search index.

Both of these use this one table:
- app/retrieval/lexical.py checks data/raw before building the BM25 index
  (the Docker build runs the same check);
- scripts/fetch_corpus.py downloads missing files and verifies them.
"""

# hashlib: computes SHA-256, a fingerprint that changes if a single byte changes.
import hashlib
# dataclass: generates __init__ and friends for a small class that only holds data.
from dataclasses import dataclass
from pathlib import Path


# frozen=True: the fields cannot be changed after creation (safe shared constants).
@dataclass(frozen=True)
class SourceDocument:
    """One required PDF: its local name, its fingerprint and where to get it."""

    filename: str   # name used in data/raw, in vector IDs and in citations
    sha256: str     # fingerprint of the exact file the corpus was built from
    url: str        # official publisher download (checked 2026-12-18)


_NIST = "https://nvlpubs.nist.gov/nistpubs"

REQUIRED_DOCUMENTS: tuple[SourceDocument, ...] = (
    SourceDocument(
        "nist-csf-2.0.pdf",
        "3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
        f"{_NIST}/CSWP/NIST.CSWP.29.pdf",
    ),
    SourceDocument(
        "nist-sp-800-53-r5.pdf",
        "fc63bcd61715d0181dd8e85998b1e6201ae3515fc6626102101cab1841e11ec6",
        f"{_NIST}/SpecialPublications/NIST.SP.800-53r5.pdf",
    ),
    SourceDocument(
        "nist-sp-800-61-r3.pdf",
        "e5593d6bb85daecec7e8d9549400c7b3473bcc3f06e469c82218073afa7fba2d",
        f"{_NIST}/SpecialPublications/NIST.SP.800-61r3.pdf",
    ),
    SourceDocument(
        "nist-sp-800-63b-4.pdf",
        "d9ab89576b5ae2cfb3ba37781110788dea27a85a5079496dbfc1a79834670afd",
        f"{_NIST}/SpecialPublications/NIST.SP.800-63B-4.pdf",
    ),
    SourceDocument(
        "cisa-zero-trust-maturity-model-v2.pdf",
        "87503c6dc3939c15437c53513c1547d274896b91f33f2c7288dcfd8e96e89796",
        "https://www.cisa.gov/sites/default/files/2023-04/CISA_Zero_Trust_Maturity_Model_Version_2_508c.pdf",
    ),
)


class CorpusError(Exception):
    """The source PDFs are missing or are not the documents the corpus was built from."""


def has_expected_content(path: Path, document: SourceDocument) -> bool:
    """True if the file at `path` is byte for byte the document we expect."""
    # read_bytes(): the raw file content; hexdigest(): the hash as readable text.
    return hashlib.sha256(path.read_bytes()).hexdigest() == document.sha256


def check_corpus(folder: Path, documents: tuple[SourceDocument, ...] = REQUIRED_DOCUMENTS) -> None:
    """Raise CorpusError, naming every problem file, unless all documents are present and unchanged.

    `documents` has a default so the app needs no argument; tests pass small fakes.
    """
    missing = [doc.filename for doc in documents if not (folder / doc.filename).is_file()]
    # Only files that exist can be compared, so the missing ones are skipped here.
    changed = [
        doc.filename for doc in documents
        if doc.filename not in missing and not has_expected_content(folder / doc.filename, doc)
    ]
    problems = []
    if missing:
        problems.append("missing: " + ", ".join(missing))
    if changed:
        problems.append("different from the original document: " + ", ".join(changed))
    if problems:
        raise CorpusError(
            f"The source corpus in {folder} is not usable ({'; '.join(problems)}). "
            "Run `python -m scripts.fetch_corpus` from backend/ to get the missing files."
        )
