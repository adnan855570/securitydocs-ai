"""Development helper: run the PDF loader on one file and preview the result.

For learning and debugging only. It is not part of the API.

Run from the backend/ folder (so the "app" package can be imported):

    python -m scripts.preview_pdf ../data/raw/example.pdf
    python -m scripts.preview_pdf ../data/raw/example.pdf --pages 5 --chars 800
"""

# argparse reads command-line arguments into an object (args.pdf_path, ...).
import argparse

from app.ingestion.pdf_loader import load_pdf


def main() -> None:
    """Load one PDF and print a short preview of its first pages."""
    parser = argparse.ArgumentParser(description="Preview text extracted from a PDF.")
    # Positional argument (no "--"): required, taken in order.
    parser.add_argument("pdf_path", help="Path to a PDF, e.g. ../data/raw/example.pdf")
    # Optional flags; type=int converts the typed text into a number.
    parser.add_argument("--pages", type=int, default=3, help="How many pages to preview")
    parser.add_argument("--chars", type=int, default=500, help="Preview length per page")
    args = parser.parse_args()

    pages = load_pdf(args.pdf_path)

    # "x if condition else y": fall back to the path if no page had text.
    print(f"Document: {pages[0].metadata.source if pages else args.pdf_path}")
    print(f"Pages extracted: {len(pages)}")

    # Only preview the first few pages: standards documents can run to
    # hundreds of pages, which would flood the terminal.
    for page in pages[: args.pages]:
        # Slice [:n] keeps only the first n characters.
        preview = page.text[: args.chars]
        if len(page.text) > args.chars:
            preview += " ..."

        print(f"\nPage {page.metadata.page_number}")
        print("-" * 32)
        print(preview)
        print("\nMetadata:")
        # model_dump() turns the Pydantic metadata into a dict; .items() gives key/value pairs.
        for field_name, value in page.metadata.model_dump().items():
            print(f"{field_name}: {value}")


# Runs main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
