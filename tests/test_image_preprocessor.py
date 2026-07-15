from pathlib import Path

import cv2
import numpy as np

from src.image_processing import (
    preprocess_image,
    preprocess_page,
    read_image,
    save_image,
)
from src.schemas import DocumentPage


def create_test_document_image(
    image_path: Path,
) -> None:
    """
    Create a basic synthetic document image for testing.

    This image is only used to verify the preprocessing module,
    not OCR accuracy.
    """

    image = np.full(
        shape=(800, 600, 3),
        fill_value=255,
        dtype=np.uint8,
    )

    cv2.putText(
        image,
        "Borrower Name: Kelly Borne",
        (40, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (80, 80, 80),
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(
        image,
        (40, 150),
        (60, 170),
        (0, 0, 0),
        2,
    )

    cv2.putText(
        image,
        "US Citizen",
        (75, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    save_image(
        image_path=image_path,
        image=image,
    )


def test_read_and_preprocess_image(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "page_1.png"

    create_test_document_image(image_path)

    original_image = read_image(image_path)
    processed_image = preprocess_image(original_image)

    assert original_image is not None
    assert processed_image is not None

    # Original image is a BGR colour image.
    assert len(original_image.shape) == 3

    # Processed image is grayscale.
    assert len(processed_image.shape) == 2

    assert processed_image.shape == original_image.shape[:2]


def test_preprocess_page(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "page_1.png"
    output_directory = tmp_path / "preprocessed"

    create_test_document_image(image_path)

    page = DocumentPage(
        page_number=1,
        width=612,
        height=792,
        rotation=0,
        extraction_source="rendered",
        image_path=image_path,
    )

    processed_page = preprocess_page(
        page=page,
        output_directory=output_directory,
    )

    assert processed_page.extraction_source == "preprocessed"
    assert processed_page.processed_image_path is not None
    assert processed_page.processed_image_path.exists()

    # The original rendered page must remain available.
    assert processed_page.image_path == image_path
    assert processed_page.image_path.exists()


def test_read_image_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_image = tmp_path / "missing.png"

    try:
        read_image(missing_image)
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        assert True