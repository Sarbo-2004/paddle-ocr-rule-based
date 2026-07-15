from pathlib import Path

import pymupdf

from src.schemas import DocumentPage


MAX_PAGES = 3
RENDER_DPI = 200


def ingest_pdf(
    pdf_path: str | Path,
    output_directory: str | Path = "output/debug",
) -> list:
    """
    Open a PDF, process its first three pages, and render them as images.

    Args:
        pdf_path:
            Path to the input PDF.

        output_directory:
            Directory where rendered images will be saved.

    Returns:
        A list of DocumentPage objects.

    Raises:
        FileNotFoundError:
            If the input PDF does not exist.

        ValueError:
            If the file is not a PDF, has no pages, or is encrypted.

        RuntimeError:
            If PyMuPDF cannot open or process the document.
    """

    pdf_path = Path(pdf_path)
    output_directory = Path(output_directory)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"Input path is not a file: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, received: {pdf_path.suffix}")

    output_directory.mkdir(parents=True, exist_ok=True)

    try:
        document = pymupdf.open(pdf_path)
    except Exception as error:
        raise RuntimeError(f"Unable to open PDF: {pdf_path}") from error

    try:
        if document.page_count == 0:
            raise ValueError("The PDF does not contain any pages.")

        if document.needs_pass:
            raise ValueError(
                "The PDF is encrypted and requires a password."
            )

        pages_to_process = min(document.page_count, MAX_PAGES)
        document_pages: list[DocumentPage] = []

        for page_index in range(pages_to_process):
            page = document.load_page(page_index)

            page_number = page_index + 1
            page_rectangle = page.rect

            image_path = (
                output_directory
                / f"{pdf_path.stem}_page_{page_number}.png"
            )

            pixmap = page.get_pixmap(
                dpi=RENDER_DPI,
                alpha=False,
            )

            pixmap.save(image_path)

            document_page = DocumentPage(
    page_number=page_number,
    width=float(page_rectangle.width),
    height=float(page_rectangle.height),
    rotation=int(page.rotation),
    extraction_source="rendered",
    image_path=image_path,
)

            document_pages.append(document_page)

        return document_pages

    finally:
        document.close()