from pathlib import Path

import cv2
import numpy as np

from src.schemas import DocumentPage


def read_image(image_path: str | Path) -> np.ndarray:
    """
    Read an image from disk.

    np.fromfile() and cv2.imdecode() are used for reliable
    handling of Windows file paths.
    """

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Page image not found: {image_path}"
        )

    if not image_path.is_file():
        raise ValueError(
            f"Image path is not a file: {image_path}"
        )

    image_bytes = np.fromfile(
        str(image_path),
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise ValueError(
            f"OpenCV could not read the image: {image_path}"
        )

    return image


def save_image(
    image_path: str | Path,
    image: np.ndarray,
) -> Path:
    """
    Save an OpenCV image to disk.

    cv2.imencode() and tofile() are used for reliable
    handling of Windows file paths.
    """

    if image is None or image.size == 0:
        raise ValueError("Cannot save an empty image.")

    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)

    extension = image_path.suffix.lower()

    if extension not in {".png", ".jpg", ".jpeg"}:
        raise ValueError(
            f"Unsupported output image format: {extension}"
        )

    success, encoded_image = cv2.imencode(
        extension,
        image,
    )

    if not success:
        raise RuntimeError(
            f"OpenCV could not encode the image: {image_path}"
        )

    encoded_image.tofile(str(image_path))

    return image_path


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Apply conservative preprocessing suitable for document OCR.

    Processing:
        1. Convert the image to grayscale.
        2. Remove minor scanner noise.
        3. Improve local contrast using CLAHE.

    Aggressive thresholding is avoided to preserve punctuation,
    thin text, table borders and checkbox marks.
    """

    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image.")

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    denoised = cv2.medianBlur(
        grayscale,
        3,
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced = clahe.apply(denoised)

    return enhanced


def preprocess_page(
    page: DocumentPage,
    output_directory: str | Path = "output/debug/preprocessed",
) -> DocumentPage:
    """
    Preprocess one rendered document page.

    The original rendered image remains unchanged. The processed
    image is saved separately and added to the DocumentPage model.
    """

    if page.extraction_source != "rendered":
        raise ValueError(
            f"Page {page.page_number} must have status 'rendered' "
            f"before preprocessing. Current status: "
            f"{page.extraction_source}"
        )

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    original_image = read_image(page.image_path)

    processed_image = preprocess_image(original_image)

    processed_image_path = (
        output_directory
        / f"{page.image_path.stem}_processed.png"
    )

    save_image(
        image_path=processed_image_path,
        image=processed_image,
    )

    return page.model_copy(
        update={
            "extraction_source": "preprocessed",
            "processed_image_path": processed_image_path,
        }
    )


def preprocess_document_pages(
    pages: list[DocumentPage],
    output_directory: str | Path = "output/debug/preprocessed",
) -> list:
    """Preprocess all rendered document pages."""

    return [
        preprocess_page(
            page=page,
            output_directory=output_directory,
        )
        for page in pages
    ]