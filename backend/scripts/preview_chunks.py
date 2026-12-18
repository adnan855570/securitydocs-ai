"""Development helper: load a PDF, chunk it, and preview the chunks.

For learning and debugging only. It is not part of the API.

Run from the backend/ folder:

    python -m scripts.preview_chunks ..\\data\\raw\\nist-csf-2.0.pdf
    python -m scripts.preview_chunks ..\\data\\raw\\nist-sp-800-53-r5.pdf --page 30 --limit 3
    python -m scripts.preview_chunks ..\\data\\raw\\nist-csf-2.0.pdf --chunk-size 500 --chunk-overlap 100
"""

# argparse reads command-line arguments into an object (args.pdf_path, ...).
import argparse

from app.ingestion.chunker import CHUNK_OVERLAP, CHUNK_SIZE, chunk_documents
from app.ingestion.pdf_loader import load_pdf


def main() -> None:
    """Load and chunk one PDF, then print a few chunks with their metadata."""
    parser = argparse.ArgumentParser(description="Preview chunks generated from a PDF.")
    # Positional argument (no "--"): required. Flags below are optional.
    parser.add_argument("pdf_path", help="Path to a PDF, e.g. ..\\data\\raw\\nist-csf-2.0.pdf")
    parser.add_argument("--limit", type=int, default=5, help="How many chunks to print")
    parser.add_argument("--chars", type=int, default=400, help="Preview length per chunk")
    parser.add_argument("--page", type=int, help="Only show chunks from this page number")
    # Exposed so you can see how different settings change the chunks.
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()

    pages = load_pdf(args.pdf_path)
    chunks = chunk_documents(pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    print(f"Document:\n{pages[0].metadata.source if pages else args.pdf_path}\n")
    print(f"Pages extracted:\n{len(pages)}\n")
    print(f"Chunks generated:\n{len(chunks)}")
    print(f"(chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap})")

    # Keep every chunk when --page is omitted, otherwise only that page's chunks.
    selected = [c for c in chunks if args.page is None or c.metadata.page_number == args.page]

    # Print only a few chunks: a 492-page document produces well over a thousand.
    for chunk in selected[: args.limit]:
        preview = chunk.text[: args.chars]
        if len(chunk.text) > args.chars:
            preview += " ..."

        print(f"\nChunk {chunk.metadata.chunk_index} (page {chunk.metadata.page_number}, "
              f"{len(chunk.text)} chars)")
        print("-" * 32)
        print(preview)
        print("\nMetadata:")
        for field_name, value in chunk.metadata.model_dump().items():
            print(f"{field_name}: {value}")


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
