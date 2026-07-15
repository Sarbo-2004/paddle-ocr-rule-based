import json
from pathlib import Path
from typing import Any


RAW_OCR_JSON_PATH = Path(
    "output/raw_ocr_output.json"
)

RAW_OCR_TEXT_PATH = Path(
    "output/raw_ocr_text.txt"
)

RAW_OCR_MARKDOWN_PATH = Path(
    "output/raw_ocr_text.md"
)


def load_raw_ocr_json(
    input_path: str | Path,
) -> dict[str, Any]:
    """Load and validate the existing raw OCR JSON cache."""

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw OCR JSON was not found: "
            f"{input_path.resolve()}"
        )

    if not input_path.is_file():
        raise ValueError(
            f"Raw OCR path is not a file: "
            f"{input_path.resolve()}"
        )

    try:
        with input_path.open(
            mode="r",
            encoding="utf-8",
        ) as input_file:
            raw_ocr_data = json.load(
                input_file
            )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Raw OCR file contains invalid JSON: "
            f"{input_path.resolve()}"
        ) from error

    if not isinstance(raw_ocr_data, dict):
        raise ValueError(
            "Raw OCR JSON root must be an object."
        )

    pages = raw_ocr_data.get("pages")

    if not isinstance(pages, list):
        raise ValueError(
            "Raw OCR JSON must contain a 'pages' list."
        )

    if not pages:
        raise ValueError(
            "Raw OCR JSON does not contain any pages."
        )

    return raw_ocr_data


def get_sorted_pages(
    raw_ocr_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return OCR pages sorted by page number."""

    pages = raw_ocr_data["pages"]

    valid_pages = [
        page
        for page in pages
        if isinstance(page, dict)
    ]

    valid_pages.sort(
        key=lambda page: page.get(
            "page_number",
            0,
        )
    )

    return valid_pages


def export_plain_text(
    raw_ocr_data: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Export page-wise OCR text to a plain TXT file.

    This contains only the recognized text and basic page-level OCR
    information. Bounding boxes remain available in the JSON cache.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pages = get_sorted_pages(
        raw_ocr_data
    )

    lines: list[str] = []

    lines.append(
        "RAW OCR TEXT EXTRACTION"
    )
    lines.append(
        "=" * 80
    )
    lines.append(
        f"Pages processed: {len(pages)}"
    )
    lines.append("")

    for page in pages:
        page_number = page.get(
            "page_number",
            "Unknown",
        )

        average_confidence = page.get(
            "average_confidence"
        )

        text_element_count = page.get(
            "text_element_count"
        )

        if text_element_count is None:
            text_elements = page.get(
                "text_elements",
                [],
            )

            text_element_count = (
                len(text_elements)
                if isinstance(
                    text_elements,
                    list,
                )
                else 0
            )

        page_text = page.get(
            "text",
            "",
        )

        if not isinstance(page_text, str):
            page_text = str(page_text)

        lines.append(
            f"PAGE {page_number}"
        )
        lines.append(
            "-" * 80
        )
        lines.append(
            f"Average OCR confidence: "
            f"{average_confidence}"
        )
        lines.append(
            f"Text elements: "
            f"{text_element_count}"
        )
        lines.append("")
        lines.append(
            page_text.strip()
            if page_text.strip()
            else "[No text recognized]"
        )
        lines.append("")
        lines.append(
            "=" * 80
        )
        lines.append("")

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        output_file.write(
            "\n".join(lines)
        )

    return output_path


def export_markdown(
    raw_ocr_data: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Export page-wise OCR text to a readable Markdown file.

    The Markdown output includes:
        - document summary;
        - page-level confidence;
        - text-element count;
        - complete OCR text for each page.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pages = get_sorted_pages(
        raw_ocr_data
    )

    total_text_elements = sum(
        len(
            page.get(
                "text_elements",
                [],
            )
        )
        for page in pages
        if isinstance(
            page.get(
                "text_elements",
                [],
            ),
            list,
        )
    )

    lines: list[str] = []

    lines.append(
        "# Raw OCR Text Extraction"
    )
    lines.append("")
    lines.append(
        "This file contains the raw text recognized by "
        "PaddleOCR before field mapping and normalization."
    )
    lines.append("")
    lines.append(
        "## Document Summary"
    )
    lines.append("")
    lines.append(
        f"- **Pages processed:** {len(pages)}"
    )
    lines.append(
        f"- **Total OCR text elements:** "
        f"{total_text_elements}"
    )
    lines.append(
        "- **Extraction source:** PaddleOCR"
    )
    lines.append("")

    for page in pages:
        page_number = page.get(
            "page_number",
            "Unknown",
        )

        average_confidence = page.get(
            "average_confidence"
        )

        text_elements = page.get(
            "text_elements",
            [],
        )

        text_element_count = (
            len(text_elements)
            if isinstance(
                text_elements,
                list,
            )
            else 0
        )

        page_text = page.get(
            "text",
            "",
        )

        if not isinstance(page_text, str):
            page_text = str(page_text)

        lines.append(
            f"## Page {page_number}"
        )
        lines.append("")
        lines.append(
            f"- **Average OCR confidence:** "
            f"{average_confidence}"
        )
        lines.append(
            f"- **Text elements:** "
            f"{text_element_count}"
        )
        lines.append("")
        lines.append(
            "### Recognized Text"
        )
        lines.append("")
        lines.append("```text")
        lines.append(
            page_text.strip()
            if page_text.strip()
            else "[No text recognized]"
        )
        lines.append("```")
        lines.append("")

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        output_file.write(
            "\n".join(lines)
        )

    return output_path


def main() -> None:
    """
    Export the existing OCR cache to TXT and Markdown.

    PaddleOCR is not initialized or executed.
    """

    print(
        f"Loading existing OCR cache: "
        f"{RAW_OCR_JSON_PATH}"
    )

    raw_ocr_data = load_raw_ocr_json(
        RAW_OCR_JSON_PATH
    )

    text_path = export_plain_text(
        raw_ocr_data=raw_ocr_data,
        output_path=RAW_OCR_TEXT_PATH,
    )

    markdown_path = export_markdown(
        raw_ocr_data=raw_ocr_data,
        output_path=RAW_OCR_MARKDOWN_PATH,
    )

    print(
        "\nRaw OCR export completed."
    )
    print(
        f"TXT output: {text_path}"
    )
    print(
        f"Markdown output: {markdown_path}"
    )
    print(
        "PaddleOCR was not executed."
    )


if __name__ == "__main__":
    main()