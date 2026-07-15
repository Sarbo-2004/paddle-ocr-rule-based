import json
from datetime import datetime, timezone
from pathlib import Path

from src.schemas import DocumentPage


def save_ocr_results(
    pages: list[DocumentPage],
    output_path: str | Path = "output/raw_ocr_output.json",
) -> Path:
    """
    Save page-wise PaddleOCR output as JSON.

    The output contains:
        - page metadata;
        - complete recognized text;
        - text elements;
        - bounding boxes;
        - OCR confidence;
        - original and preprocessed image paths.

    Args:
        pages:
            Pages after PaddleOCR processing.

        output_path:
            Destination JSON file.

    Returns:
        Path of the generated JSON file.
    """

    if not pages:
        raise ValueError("No OCR pages were provided.")

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    page_results = []

    for page in pages:
        if page.extraction_source != "paddleocr":
            raise ValueError(
                f"Page {page.page_number} has not completed OCR. "
                f"Current status: {page.extraction_source}"
            )

        page_results.append(
            {
                "page_number": page.page_number,
                "width": page.width,
                "height": page.height,
                "rotation": page.rotation,
                "extraction_source": page.extraction_source,
                "image_path": str(page.image_path),
                "processed_image_path": (
                    str(page.processed_image_path)
                    if page.processed_image_path
                    else None
                ),
                "average_confidence": page.average_confidence,
                "text_length": len(page.text),
                "text_element_count": len(page.text_elements),
                "text": page.text,
                "text_elements": [
                    element.model_dump(mode="json")
                    for element in page.text_elements
                ],
                "tables": [
                    table.model_dump(mode="json")
                    for table in page.tables
                ],
            }
        )

    output_data = {
        "document_metadata": {
            "pages_processed": len(pages),
            "page_numbers": [
                page.page_number
                for page in pages
            ],
            "total_text_elements": sum(
                len(page.text_elements)
                for page in pages
            ),
            "generated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },
        "pages": page_results,
    }

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as json_file:
        json.dump(
            output_data,
            json_file,
            indent=2,
            ensure_ascii=False,
        )

    return output_path