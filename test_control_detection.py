import json
from pathlib import Path
import re

from rapidfuzz import fuzz
from src.schemas import TextElement
import cv2
import numpy as np

from src.field_mapping.text_index import OCRTextIndex
from src.image_processing import (
    detect_control_near_label,
    draw_control_detection,
    load_grayscale_image,
)
from src.schemas import DocumentPage


OCR_CACHE_PATH = Path(
    "output/raw_ocr_output.json"
)

OUTPUT_DIRECTORY = Path(
    "output/debug/control_detection"
)


CONTROL_TESTS = {
    1: {
        "credit_individual": (
            "applying for individual credit"
        ),
        "credit_joint": (
            "applying for joint credit"
        ),
        "citizenship_us": "U.S. Citizen",
        "citizenship_permanent": (
            "Permanent Resident Alien"
        ),
        "marital_married": "Married",
        "marital_separated": "Separated",
        "marital_unmarried": "Unmarried",
    },
    3: {
        "loan_purchase": "Purchase",
        "loan_refinance": "Refinance",
        "occupancy_primary": (
            "Primary Residence"
        ),
        "occupancy_investment": (
            "Investment Property"
        ),
        "gift_equity": "Gift of Equity",
    },
}


def load_cached_pages() -> list:
    """
    Load OCR pages from the existing cache.

    PaddleOCR is not executed by this function.
    """

    if not OCR_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"OCR cache not found: "
            f"{OCR_CACHE_PATH.resolve()}"
        )

    if not OCR_CACHE_PATH.is_file():
        raise ValueError(
            f"OCR cache path is not a file: "
            f"{OCR_CACHE_PATH.resolve()}"
        )

    try:
        with OCR_CACHE_PATH.open(
            mode="r",
            encoding="utf-8",
        ) as cache_file:
            cached_data = json.load(
                cache_file
            )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"OCR cache contains invalid JSON: "
            f"{OCR_CACHE_PATH.resolve()}"
        ) from error

    if not isinstance(cached_data, dict):
        raise ValueError(
            "OCR cache root must be a JSON object."
        )

    pages_data = cached_data.get("pages")

    if not isinstance(pages_data, list):
        raise ValueError(
            "OCR cache must contain a 'pages' list."
        )

    if not pages_data:
        raise ValueError(
            "OCR cache does not contain any pages."
        )

    pages: list[DocumentPage] = []

    for page_data in pages_data:
        if not isinstance(page_data, dict):
            raise ValueError(
                "Every cached page must be a JSON object."
            )

        validated_data = page_data.copy()

        # These are derived cache fields rather than fields in the
        # strict DocumentPage Pydantic schema.
        validated_data.pop(
            "text_length",
            None,
        )

        validated_data.pop(
            "text_element_count",
            None,
        )

        page = DocumentPage.model_validate(
            validated_data
        )

        pages.append(page)

    pages.sort(
        key=lambda page: page.page_number
    )

    return pages


def save_debug_image(
    image_path: Path,
    image: np.ndarray,
) -> None:
    """Save an annotated OpenCV debug image."""

    if image is None or image.size == 0:
        raise ValueError(
            "Cannot save an empty debug image."
        )

    image_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success, encoded_image = cv2.imencode(
        ".png",
        image,
    )

    if not success:
        raise RuntimeError(
            f"Could not encode image: "
            f"{image_path.resolve()}"
        )

    encoded_image.tofile(
        str(image_path)
    )


def get_required_page(
    pages: list[DocumentPage],
    page_number: int,
) -> DocumentPage:
    """Get one required page from the cached OCR output."""

    page = next(
        (
            current_page
            for current_page in pages
            if current_page.page_number
            == page_number
        ),
        None,
    )

    if page is None:
        raise ValueError(
            f"Page {page_number} is missing "
            "from the OCR cache."
        )

    return page


def get_page_image_path(
    page: DocumentPage,
) -> Path:
    """
    Return the original rendered page image.

    OCR preprocessing can alter thin checkbox and radio-button
    borders, so control detection should operate on the original
    rendered page whenever it is available.
    """

    image_path = Path(page.image_path)

    if not image_path.exists():
        if page.processed_image_path is None:
            raise FileNotFoundError(
                f"No image is available for Page "
                f"{page.page_number}."
            )

        image_path = Path(
            page.processed_image_path
        )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Page {page.page_number} image not found: "
            f"{image_path.resolve()}"
        )

    return image_path

CONTROL_PREFIX_PATTERN = re.compile(
    r"^[\s©●◉☑☒■○口☐oO]+"
)


def normalize_label_text(
    value: str,
) -> str:
    """
    Normalize an OCR option label for matching.

    Leading checkbox/radio symbols are removed so that:

        'O Married' -> 'married'
        '© Individual' -> 'individual'
    """

    cleaned_value = CONTROL_PREFIX_PATTERN.sub(
        "",
        value.strip(),
    )

    cleaned_value = re.sub(
        r"[^\w\s/-]",
        " ",
        cleaned_value,
    )

    return " ".join(
        cleaned_value.lower().split()
    )


def find_best_option_element(
    text_index: OCRTextIndex,
    option_label: str,
) -> TextElement | None:
    """
    Find the OCR element most likely to represent an actual option.

    Preference order:
        1. Exact normalized match.
        2. OCR text ending with the option label.
        3. Shortest high-similarity match.

    This avoids selecting explanatory sentences or table headers.
    """

    normalized_label = normalize_label_text(
        option_label
    )

    candidates: list[
        tuple[float, TextElement]
    ] = []

    for element in text_index.elements:
        normalized_element = normalize_label_text(
            element.text
        )

        if not normalized_element:
            continue

        similarity = fuzz.ratio(
            normalized_element,
            normalized_label,
        )

        exact_match = (
            normalized_element
            == normalized_label
        )

        ends_with_match = (
            normalized_element.endswith(
                normalized_label
            )
        )

        contains_match = (
            normalized_label
            in normalized_element
        )

        if not (
            exact_match
            or ends_with_match
            or contains_match
            or similarity >= 82
        ):
            continue

        if exact_match:
            match_priority = 1000.0

        elif ends_with_match:
            match_priority = 800.0

        elif contains_match:
            match_priority = 600.0

        else:
            match_priority = similarity

        # Prefer shorter OCR text because an option label is generally
        # shorter than explanatory text or a table heading.
        length_penalty = abs(
            len(normalized_element)
            - len(normalized_label)
        )

        score = (
            match_priority
            - length_penalty * 2
        )

        candidates.append(
            (score, element)
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda candidate: candidate[0],
        reverse=True,
    )

    return candidates[0][1]

def main() -> None:
    """Run isolated OpenCV control-detection diagnostics."""

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    pages = load_cached_pages()

    print(
        f"Cached OCR pages loaded: {len(pages)}"
    )

    print(
        "PaddleOCR was not executed."
    )

    all_results: dict[
        str,
        dict[str, dict],
    ] = {}

    for page_number, field_tests in (
        CONTROL_TESTS.items()
    ):
        page = get_required_page(
            pages=pages,
            page_number=page_number,
        )

        image_path = get_page_image_path(
            page
        )

        image = load_grayscale_image(
            image_path
        )

        annotated_image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR,
        )

        text_index = OCRTextIndex(
            page.text_elements
        )

        page_results: dict[
            str,
            dict,
        ] = {}

        print(f"\nPage {page_number}")
        print(f"Image: {image_path}")

        for field_name, option_label in (
            field_tests.items()
        ):
            label_element = find_best_option_element(
    text_index=text_index,
    option_label=option_label,
)


            if label_element is None:
                page_results[field_name] = {
                    "label": option_label,
                    "state": "label_not_found",
                }

                print(
                    f"  {field_name}: "
                    "label not found"
                )

                continue

            detection = detect_control_near_label(
                image=image,
                label_box=(
                    label_element.bounding_box
                ),
            )

            page_results[field_name] = {
                "label": option_label,
                "ocr_text": label_element.text,
                "state": detection.state,
                "confidence": (
                    detection.confidence
                ),
                "fill_ratio": (
                    detection.fill_ratio
                ),
                "shape": detection.shape,
                "bounding_box": (
                    detection.bounding_box.model_dump(
                        mode="json"
                    )
                    if detection.bounding_box
                    else None
                ),
            }

            annotated_image = (
                draw_control_detection(
                    image=annotated_image,
                    detection=detection,
                    label=field_name,
                )
            )

            print(
                f"  {field_name}: "
                f"state={detection.state}, "
                f"fill={detection.fill_ratio}, "
                f"shape={detection.shape}, "
                f"confidence="
                f"{detection.confidence}"
            )

        all_results[str(page_number)] = (
            page_results
        )

        debug_image_path = (
            OUTPUT_DIRECTORY
            / f"page_{page_number}_controls.png"
        )

        save_debug_image(
            image_path=debug_image_path,
            image=annotated_image,
        )

        print(
            f"  Debug image saved: "
            f"{debug_image_path}"
        )

    result_path = (
        OUTPUT_DIRECTORY
        / "control_detection_results.json"
    )

    with result_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            all_results,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"\nDetection results saved: "
        f"{result_path}"
    )


if __name__ == "__main__":
    main()