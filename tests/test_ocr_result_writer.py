import json
from pathlib import Path

from src.extraction.ocr_result_writer import save_ocr_results
from src.schemas import (
    BoundingBox,
    DocumentPage,
    TextElement,
)


def test_save_ocr_results(
    tmp_path: Path,
) -> None:
    page_image = tmp_path / "page_1.png"
    processed_image = tmp_path / "page_1_processed.png"

    page_image.touch()
    processed_image.touch()

    text_element = TextElement(
        text="Borrower Name",
        confidence=0.97,
        bounding_box=BoundingBox(
            x1=100,
            y1=80,
            x2=240,
            y2=105,
        ),
        page_number=1,
    )

    page = DocumentPage(
        page_number=1,
        width=612,
        height=792,
        rotation=0,
        extraction_source="paddleocr",
        image_path=page_image,
        processed_image_path=processed_image,
        text="Borrower Name",
        text_elements=[text_element],
        average_confidence=0.97,
    )

    output_path = tmp_path / "raw_ocr_output.json"

    generated_path = save_ocr_results(
        pages=[page],
        output_path=output_path,
    )

    assert generated_path.exists()

    with generated_path.open(
        mode="r",
        encoding="utf-8",
    ) as json_file:
        result = json.load(json_file)

    assert result["document_metadata"]["pages_processed"] == 1
    assert result["document_metadata"]["total_text_elements"] == 1

    first_page = result["pages"][0]

    assert first_page["page_number"] == 1
    assert first_page["extraction_source"] == "paddleocr"
    assert first_page["text"] == "Borrower Name"
    assert first_page["average_confidence"] == 0.97

    first_element = first_page["text_elements"][0]

    assert first_element["text"] == "Borrower Name"
    assert first_element["confidence"] == 0.97
    assert first_element["bounding_box"]["x1"] == 100


def test_save_ocr_results_rejects_empty_pages(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "raw_ocr_output.json"

    try:
        save_ocr_results(
            pages=[],
            output_path=output_path,
        )
        assert False, "Expected ValueError"

    except ValueError as error:
        assert str(error) == "No OCR pages were provided."