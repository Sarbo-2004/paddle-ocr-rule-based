from pathlib import Path

import pymupdf

from src.ingestion import ingest_pdf


def create_test_pdf(
    pdf_path: Path,
    page_count: int = 4,
) -> None:
    document = pymupdf.open()

    for _ in range(page_count):
        document.new_page(
            width=612,
            height=792,
        )

    document.save(pdf_path)
    document.close()


def test_ingest_pdf_renders_only_first_three_pages(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "scanned_document.pdf"
    output_directory = tmp_path / "rendered_pages"

    create_test_pdf(
        pdf_path=pdf_path,
        page_count=4,
    )

    pages = ingest_pdf(
        pdf_path=pdf_path,
        output_directory=output_directory,
    )

    assert len(pages) == 3

    for page_number, page in enumerate(pages, start=1):
        assert page.page_number == page_number
        assert page.extraction_source == "rendered"
        assert page.image_path.exists()
        assert page.image_path.suffix == ".png"
        assert page.text == ""
        assert page.text_elements == []


def test_ingest_pdf_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_pdf = tmp_path / "missing.pdf"

    try:
        ingest_pdf(missing_pdf)
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        assert True