from pathlib import Path
from typing import Any

import numpy as np
from paddleocr import PaddleOCR

from src.schemas import BoundingBox, DocumentPage, TextElement


def validate_model_directory(
    model_directory: Path,
    model_name: str,
) -> None:
    """Validate that a local PaddleOCR model directory exists."""

    if not model_directory.exists():
        raise FileNotFoundError(
            f"{model_name} directory not found: "
            f"{model_directory.resolve()}"
        )

    if not model_directory.is_dir():
        raise ValueError(
            f"{model_name} path is not a directory: "
            f"{model_directory.resolve()}"
        )

    model_files = {
        file_path.name
        for file_path in model_directory.iterdir()
        if file_path.is_file()
    }

    expected_files = {
        "inference.json",
        "inference.pdmodel",
        "model.json",
    }

    if not model_files.intersection(expected_files):
        raise ValueError(
            f"{model_name} directory does not contain a recognized "
            f"Paddle inference model: {model_directory.resolve()}"
        )


def create_ocr_engine(
    model_root: str | Path = "official_models",
) -> PaddleOCR:
    """Create PaddleOCR using locally downloaded models."""

    model_root = Path(model_root)

    document_orientation_directory = (
        model_root / "PP-LCNet_x1_0_doc_ori"
    )
    textline_orientation_directory = (
        model_root / "PP-LCNet_x1_0_textline_ori"
    )
    detection_model_directory = (
        model_root / "PP-OCRv6_medium_det"
    )
    recognition_model_directory = (
        model_root / "PP-OCRv6_medium_rec"
    )

    validate_model_directory(
        document_orientation_directory,
        "Document orientation model",
    )
    validate_model_directory(
        textline_orientation_directory,
        "Text-line orientation model",
    )
    validate_model_directory(
        detection_model_directory,
        "Text detection model",
    )
    validate_model_directory(
        recognition_model_directory,
        "Text recognition model",
    )

    print("Using local PaddleOCR models:")
    print(
        "  Document orientation:",
        document_orientation_directory.resolve(),
    )
    print(
        "  Text-line orientation:",
        textline_orientation_directory.resolve(),
    )
    print(
        "  Text detection:",
        detection_model_directory.resolve(),
    )
    print(
        "  Text recognition:",
        recognition_model_directory.resolve(),
    )

    return PaddleOCR(
        device="cpu",
        doc_orientation_classify_model_name=(
            "PP-LCNet_x1_0_doc_ori"
        ),
        doc_orientation_classify_model_dir=str(
            document_orientation_directory.resolve()
        ),
        textline_orientation_model_name=(
            "PP-LCNet_x1_0_textline_ori"
        ),
        textline_orientation_model_dir=str(
            textline_orientation_directory.resolve()
        ),
        text_detection_model_name="PP-OCRv6_medium_det",
        text_detection_model_dir=str(
            detection_model_directory.resolve()
        ),
        text_recognition_model_name="PP-OCRv6_medium_rec",
        text_recognition_model_dir=str(
            recognition_model_directory.resolve()
        ),
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )


def get_result_data(result: Any) -> dict[str, Any]:
    """Convert a PaddleOCR result object to a dictionary."""

    if isinstance(result, dict):
        return result

    if hasattr(result, "json"):
        result_data = result.json

        if callable(result_data):
            result_data = result_data()

        if isinstance(result_data, dict):
            return result_data

    raise TypeError(
        "Unsupported PaddleOCR result type: "
        f"{type(result).__name__}"
    )


def get_ocr_payload(
    result_data: dict[str, Any],
) -> dict[str, Any]:
    """Get the actual OCR result payload."""

    payload = result_data.get("res", result_data)

    if not isinstance(payload, dict):
        raise TypeError(
            "PaddleOCR result payload must be a dictionary."
        )

    return payload


def polygon_to_bounding_box(
    polygon: Any,
) -> BoundingBox:
    """Convert an OCR polygon into a rectangular bounding box."""

    points = np.asarray(
        polygon,
        dtype=np.float32,
    ).reshape(-1, 2)

    if len(points) < 2:
        raise ValueError(
            "OCR polygon must contain at least two points."
        )

    x1 = max(float(np.min(points[:, 0])), 0.0)
    y1 = max(float(np.min(points[:, 1])), 0.0)
    x2 = float(np.max(points[:, 0]))
    y2 = float(np.max(points[:, 1]))

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Invalid OCR bounding box: {(x1, y1, x2, y2)}"
        )

    return BoundingBox(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def extract_text_elements(
    payload: dict[str, Any],
    page_number: int,
) -> list:
    """Convert PaddleOCR output into TextElement objects."""

    recognized_texts = payload.get("rec_texts") or []
    recognized_scores = payload.get("rec_scores") or []

    polygons = payload.get("rec_polys")

    if polygons is None:
        polygons = payload.get("dt_polys")

    if polygons is None:
        polygons = []

    result_count = min(
        len(recognized_texts),
        len(recognized_scores),
        len(polygons),
    )

    text_elements: list[TextElement] = []

    for index in range(result_count):
        text = str(recognized_texts[index]).strip()
        confidence = float(recognized_scores[index])

        if not text:
            continue

        if confidence < 0.30:
            continue

        try:
            bounding_box = polygon_to_bounding_box(
                polygons[index]
            )
        except (TypeError, ValueError):
            continue

        text_elements.append(
            TextElement(
                text=text,
                confidence=max(
                    0.0,
                    min(confidence, 1.0),
                ),
                bounding_box=bounding_box,
                page_number=page_number,
                source="paddleocr",
            )
        )

    return text_elements


def sort_text_elements(
    text_elements: list[TextElement],
) -> list:
    """Sort OCR elements approximately in reading order."""

    return sorted(
        text_elements,
        key=lambda element: (
            round(element.bounding_box.y1 / 10) * 10,
            element.bounding_box.x1,
        ),
    )


def calculate_average_confidence(
    text_elements: list[TextElement],
) -> float | None:
    """Calculate average OCR confidence for one page."""

    if not text_elements:
        return None

    average_confidence = sum(
        element.confidence
        for element in text_elements
    ) / len(text_elements)

    return round(average_confidence, 4)


def extract_page_with_paddleocr(
    page: DocumentPage,
    ocr_engine: PaddleOCR,
) -> DocumentPage:
    """Run PaddleOCR on one preprocessed page."""

    if page.extraction_source != "preprocessed":
        raise ValueError(
            f"Page {page.page_number} must have status "
            f"'preprocessed'. Current status: "
            f"{page.extraction_source}"
        )

    if page.processed_image_path is None:
        raise ValueError(
            f"Page {page.page_number} has no processed image."
        )

    image_path = Path(page.processed_image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Processed image not found: {image_path}"
        )

    try:
        results = ocr_engine.predict(
            input=str(image_path),
        )
    except Exception as error:
        raise RuntimeError(
            f"PaddleOCR failed on page {page.page_number}"
        ) from error

    text_elements: list[TextElement] = []

    for result in results:
        result_data = get_result_data(result)
        payload = get_ocr_payload(result_data)

        text_elements.extend(
            extract_text_elements(
                payload=payload,
                page_number=page.page_number,
            )
        )

    text_elements = sort_text_elements(text_elements)

    page_text = "\n".join(
        element.text
        for element in text_elements
    )

    average_confidence = calculate_average_confidence(
        text_elements
    )

    return page.model_copy(
        update={
            "extraction_source": "paddleocr",
            "text": page_text,
            "text_elements": text_elements,
            "average_confidence": average_confidence,
        }
    )


def extract_document_with_paddleocr(
    pages: list[DocumentPage],
    ocr_engine: PaddleOCR,
) -> list:
    """Run PaddleOCR on every preprocessed document page."""

    extracted_pages: list[DocumentPage] = []

    for page in pages:
        print(f"Running OCR on page {page.page_number}...")

        extracted_page = extract_page_with_paddleocr(
            page=page,
            ocr_engine=ocr_engine,
        )

        extracted_pages.append(extracted_page)

    return extracted_pages