import json
from pathlib import Path

from src.field_mapping import (
    ControlGroupExtractor,
)
from src.schemas import DocumentPage


OCR_CACHE_PATH = Path(
    "output/raw_ocr_output.json"
)

OUTPUT_PATH = Path(
    "output/debug/control_group_results.json"
)


FIELDS_TO_TEST = {
    1: [
        "citizenship_status",
        "credit_type",
        "marital_status",
    ],
    3: [
        "loan_purpose",
        "occupancy_type",
        "mixed_use_property",
        "manufactured_home",
        "gift_deposited",
    ],
}


EXPECTED_VALUES = {
    "citizenship_status": "U.S. Citizen",
    "credit_type": "Individual",
    "marital_status": "Unmarried",
    "loan_purpose": "Purchase",
    "occupancy_type": "Primary Residence",
    "mixed_use_property": False,
    "manufactured_home": False,
    "gift_deposited": False,
}


def load_cached_pages() -> list:
    """
    Load DocumentPage objects without running PaddleOCR.
    """

    if not OCR_CACHE_PATH.exists():
        raise FileNotFoundError(
            f"OCR cache not found: "
            f"{OCR_CACHE_PATH.resolve()}"
        )

    with OCR_CACHE_PATH.open(
        mode="r",
        encoding="utf-8",
    ) as cache_file:
        cache_data = json.load(
            cache_file
        )

    pages: list[DocumentPage] = []

    for page_data in cache_data["pages"]:
        validated_data = page_data.copy()

        validated_data.pop(
            "text_length",
            None,
        )

        validated_data.pop(
            "text_element_count",
            None,
        )

        pages.append(
            DocumentPage.model_validate(
                validated_data
            )
        )

    return pages


def main() -> None:
    pages = load_cached_pages()

    extractor = ControlGroupExtractor(
        config_path=(
            "config/control_fields.yaml"
        )
    )

    results = {}

    passed = 0
    failed = 0
    unresolved = 0

    for page_number, field_names in (
        FIELDS_TO_TEST.items()
    ):
        page = next(
            current_page
            for current_page in pages
            if current_page.page_number
            == page_number
        )

        print(f"\nPage {page_number}")

        for field_name in field_names:
            result = extractor.extract(
                field_name=field_name,
                page=page,
                use_visual_fallback=True,
            )

            expected_value = (
                EXPECTED_VALUES[field_name]
            )

            is_correct = (
                result.value == expected_value
            )

            if result.value is None:
                unresolved += 1
                test_status = "UNRESOLVED"

            elif is_correct:
                passed += 1
                test_status = "PASS"

            else:
                failed += 1
                test_status = "FAIL"

            results[field_name] = {
                "expected": expected_value,
                "actual": result.value,
                "test_status": test_status,
                "result": result.model_dump(
                    mode="json"
                ),
            }

            print(
                f"  {field_name}: "
                f"expected={expected_value!r}, "
                f"actual={result.value!r}, "
                f"status={result.status}, "
                f"method={result.method}, "
                f"confidence={result.confidence}, "
                f"test={test_status}"
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            results,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nControl group test summary:")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Unresolved: {unresolved}")
    print(f"  Output: {OUTPUT_PATH}")

    if failed > 0:
        raise RuntimeError(
            f"{failed} control fields returned "
            "an incorrect value."
        )


if __name__ == "__main__":
    main()