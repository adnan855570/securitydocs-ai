"""Download and verify the five source PDFs (Step 15A.1).

The PDFs are not in Git. This script gets each one from its official publisher
and accepts it only if its SHA-256 fingerprint matches the document the search
index was built from. A newer revision is therefore refused, never used.

Run from the backend/ folder:

  python -m scripts.fetch_corpus            # download what is missing, then verify all
  python -m scripts.fetch_corpus --check    # verify only, no network

Existing files are never overwritten. No API key is needed and nothing is paid.

Some sites refuse scripts (cisa.gov does, checked 2026-12-18). We respect that and do
not pretend to be a browser: the script prints the link, you download that file by
hand, and a second run verifies it.
"""

# argparse: reads command-line options such as --check.
import argparse
# urllib.request: the standard library's HTTP client.
import urllib.request
from pathlib import Path

from app.ingestion.corpus_manifest import (
    REQUIRED_DOCUMENTS,
    CorpusError,
    SourceDocument,
    check_corpus,
    has_expected_content,
)

# backend/scripts/fetch_corpus.py -> parents[2] = repository root.
DEFAULT_FOLDER = Path(__file__).resolve().parents[2] / "data" / "raw"

# Give up on a server that stays silent for this many seconds.
TIMEOUT_SECONDS = 60


def download(document: SourceDocument, folder: Path) -> None:
    """Fetch one document and store it only after its fingerprint was verified."""
    # The User-Agent header says honestly which program is asking.
    request = urllib.request.Request(document.url, headers={"User-Agent": "corpus-fetch/1.0"})
    # The URLs are fixed https addresses from our own manifest, never user input (bandit B310).
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # nosec B310
        content = response.read()

    # Write under a temporary name first. If anything goes wrong, no half-finished
    # or wrong file is left under the real name.
    temporary = folder / (document.filename + ".part")
    try:
        temporary.write_bytes(content)
        if not has_expected_content(temporary, document):
            raise CorpusError(
                f"{document.filename}: the file at {document.url} is not the document this corpus was "
                "built from (the publisher may have replaced it). It was not saved."
            )
        # rename() moves the verified file to its final name in one step.
        temporary.rename(folder / document.filename)
    finally:
        # missing_ok=True: after a successful rename there is nothing left to delete.
        temporary.unlink(missing_ok=True)


def main() -> None:
    """Download missing documents (unless --check), then verify the whole corpus."""
    parser = argparse.ArgumentParser(description="Download and verify the source PDFs.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_FOLDER, help="folder for the PDFs")
    parser.add_argument("--check", action="store_true", help="verify only, download nothing")
    args = parser.parse_args()

    try:
        if not args.check:
            args.data_dir.mkdir(parents=True, exist_ok=True)
            for document in REQUIRED_DOCUMENTS:
                if (args.data_dir / document.filename).exists():
                    continue   # never overwrite a file that is already there
                print(f"Downloading {document.filename} ...")
                try:
                    download(document, args.data_dir)
                # OSError covers network failures, refusals such as HTTP 403, and disk errors.
                except (CorpusError, OSError) as exc:
                    # Keep going: one refused file must not block the others.
                    print(f"  Not downloaded: {exc}\n  Open {document.url}\n"
                          f"  in a browser and save it as {args.data_dir / document.filename}")
        check_corpus(args.data_dir, REQUIRED_DOCUMENTS)
    except (CorpusError, OSError) as exc:
        # SystemExit with a message: prints it and ends with a non-zero exit code.
        raise SystemExit(f"Corpus not ready: {exc}") from exc
    print(f"All {len(REQUIRED_DOCUMENTS)} source documents are present and verified.")


if __name__ == "__main__":
    main()
