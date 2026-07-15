import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.extraction import (
    create_ocr_engine,
    extract_document_with_paddleocr,
    save_ocr_results,
)
from src.field_mapping import (
    extract_financial_information,
    extract_page_one,
    extract_page_three,
)
from src.image_processing import (
    preprocess_document_pages,
)
from src.ingestion import ingest_pdf
from src.schemas import (
    DocumentPage,
    FinancialInformation,
    LoanApplication,
    PageOneData,
    PageThreeData,
)


# -------------------------------------------------------------------
# Project paths
# -------------------------------------------------------------------

PDF_PATH = Path(
    "input/first_3_pages.pdf"
)

RAW_OCR_OUTPUT_PATH = Path(
    "output/raw_ocr_output.json"
)

PAGE_ONE_OUTPUT_PATH = Path(
    "output/page_one_output.json"
)

FINANCIAL_OUTPUT_PATH = Path(
    "output/financial_output.json"
)

PAGE_THREE_OUTPUT_PATH = Path(
    "output/page_three_output.json"
)

FINAL_OUTPUT_PATH = Path(
    "output/loan_application.json"
)

RENDERED_IMAGES_DIRECTORY = Path(
    "output/debug/rendered"
)

PREPROCESSED_IMAGES_DIRECTORY = Path(
    "output/debug/preprocessed"
)


# -------------------------------------------------------------------
# JSON serialization
# -------------------------------------------------------------------

def convert_to_json_compatible(
    value: Any,
) -> Any:
    """
    Recursively convert Python and Pydantic values into clean
    JSON-compatible values.

    Important conversions:
        Decimal -> float
        date -> ISO date string
        Path -> string
        BaseModel -> dictionary
    """

    if isinstance(value, BaseModel):
        return convert_to_json_compatible(
            value.model_dump(
                mode="python",
            )
        )

    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, (date, datetime)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            key: convert_to_json_compatible(
                item
            )
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            convert_to_json_compatible(item)
            for item in value
        ]

    return value


def save_json_output(
    data: BaseModel | dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Save a Pydantic model or dictionary as formatted JSON.

    Decimal financial values are written as JSON numbers rather than
    strings.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_data = convert_to_json_compatible(
        data
    )

    with output_path.open(
        mode="w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            output_data,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    return output_path


# -------------------------------------------------------------------
# OCR cache loading
# -------------------------------------------------------------------

def load_cached_ocr_results(
    cache_path: str | Path,
) -> list:
    """Load previously generated OCR results."""

    cache_path = Path(cache_path)

    if not cache_path.exists():
        raise FileNotFoundError(
            f"OCR cache file not found: {cache_path}"
        )

    if not cache_path.is_file():
        raise ValueError(
            f"OCR cache path is not a file: {cache_path}"
        )

    try:
        with cache_path.open(
            mode="r",
            encoding="utf-8",
        ) as cache_file:
            cached_data = json.load(
                cache_file
            )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"OCR cache contains invalid JSON: "
            f"{cache_path}"
        ) from error

    if not isinstance(cached_data, dict):
        raise ValueError(
            "OCR cache must contain a JSON object."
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
                "Each cached page must be a JSON object."
            )

        validated_page_data = page_data.copy()

        # These are derived reporting fields and are not members of
        # the strict DocumentPage Pydantic schema.
        validated_page_data.pop(
            "text_length",
            None,
        )

        validated_page_data.pop(
            "text_element_count",
            None,
        )

        page = DocumentPage.model_validate(
            validated_page_data
        )

        if page.extraction_source != "paddleocr":
            raise ValueError(
                f"Cached Page {page.page_number} "
                f"has status "
                f"'{page.extraction_source}'. "
                "Expected 'paddleocr'."
            )

        pages.append(page)

    pages.sort(
        key=lambda page: page.page_number
    )

    page_numbers = [
        page.page_number
        for page in pages
    ]

    if len(page_numbers) != len(
        set(page_numbers)
    ):
        raise ValueError(
            "OCR cache contains duplicate page numbers."
        )

    return pages


# -------------------------------------------------------------------
# Complete OCR pipeline
# -------------------------------------------------------------------

def run_ocr_pipeline() -> list:
    """
    Render the PDF, preprocess the pages, run PaddleOCR, and create
    the OCR cache.
    """

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Input PDF not found: {PDF_PATH}"
        )

    print(
        "\nOCR cache is unavailable or OCR was forced."
    )

    print(
        "Starting the complete OCR pipeline..."
    )

    pages = ingest_pdf(
        pdf_path=PDF_PATH,
        output_directory=(
            RENDERED_IMAGES_DIRECTORY
        ),
    )

    print(
        f"PDF rendering completed. "
        f"Pages rendered: {len(pages)}"
    )

    pages = preprocess_document_pages(
        pages=pages,
        output_directory=(
            PREPROCESSED_IMAGES_DIRECTORY
        ),
    )

    print("OpenCV preprocessing completed.")

    print("Initializing local PaddleOCR models...")

    ocr_engine = create_ocr_engine()

    pages = extract_document_with_paddleocr(
        pages=pages,
        ocr_engine=ocr_engine,
    )

    print("PaddleOCR processing completed.")

    generated_cache_path = save_ocr_results(
        pages=pages,
        output_path=RAW_OCR_OUTPUT_PATH,
    )

    print(
        f"Raw OCR output saved: "
        f"{generated_cache_path}"
    )

    return pages


def get_ocr_pages(
    force_ocr: bool = False,
) -> list:
    """
    Load the OCR cache when available.

    PaddleOCR runs only if:
        - the OCR cache is missing;
        - the OCR cache is invalid;
        - force_ocr=True.
    """

    if (
        RAW_OCR_OUTPUT_PATH.exists()
        and not force_ocr
    ):
        print(
            f"\nLoading cached OCR output: "
            f"{RAW_OCR_OUTPUT_PATH}"
        )

        try:
            pages = load_cached_ocr_results(
                cache_path=RAW_OCR_OUTPUT_PATH,
            )

        except (
            ValueError,
            FileNotFoundError,
        ) as error:
            print(
                f"Cached OCR output could not be "
                f"loaded: {error}"
            )

            print(
                "The complete OCR pipeline "
                "will run again."
            )

            return run_ocr_pipeline()

        print(
            "Cached OCR output loaded successfully. "
            "PaddleOCR was not executed."
        )

        return pages

    return run_ocr_pipeline()


# -------------------------------------------------------------------
# Page lookup
# -------------------------------------------------------------------

def get_required_page(
    pages: list[DocumentPage],
    page_number: int,
) -> DocumentPage:
    """Return one required page from OCR results."""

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
            "from the OCR output."
        )

    return page


# -------------------------------------------------------------------
# Individual extraction stages
# -------------------------------------------------------------------

def process_page_one(
    page_one: DocumentPage,
) -> PageOneData:
    """Extract, validate, and save Page 1 information."""

    print("\nExtracting Page 1 fields...")

    data = extract_page_one(
        page=page_one
    )

    generated_path = save_json_output(
        data=data,
        output_path=PAGE_ONE_OUTPUT_PATH,
    )

    print("Page 1 field extraction completed.")

    print(
        f"Page 1 output saved: {generated_path}"
    )

    print(
        f"Borrower name extracted: "
        f"{data.borrower_information.borrower_name is not None}"
    )

    print(
        f"Date of birth extracted: "
        f"{data.borrower_information.date_of_birth is not None}"
    )

    print(
        f"Base income extracted: "
        f"{data.income_information.base_income is not None}"
    )

    return data


def process_financial_information(
    page_two: DocumentPage,
    page_three: DocumentPage,
) -> FinancialInformation:
    """Extract and save assets and cross-page liabilities."""

    print(
        "\nExtracting assets and "
        "cross-page liabilities..."
    )

    data = extract_financial_information(
        page_two=page_two,
        page_three=page_three,
    )

    generated_path = save_json_output(
        data=data,
        output_path=FINANCIAL_OUTPUT_PATH,
    )

    print("Financial extraction completed.")

    print(
        f"Financial output saved: "
        f"{generated_path}"
    )

    print(
        f"Assets extracted: "
        f"{len(data.asset_information.assets)}"
    )

    print(
        f"Asset total matches rows: "
        f"{data.asset_information.total_matches}"
    )

    print(
        f"Liabilities extracted: "
        f"{len(data.liability_information.liabilities)}"
    )

    return data


def process_page_three(
    page_three: DocumentPage,
) -> PageThreeData:
    """Extract and save Page 3 information."""

    print("\nExtracting Page 3 fields...")

    data = extract_page_three(
        page=page_three
    )

    generated_path = save_json_output(
        data=data,
        output_path=PAGE_THREE_OUTPUT_PATH,
    )

    print("Page 3 field extraction completed.")

    print(
        f"Page 3 output saved: {generated_path}"
    )

    print(
        f"Loan amount extracted: "
        f"{data.loan_information.loan_amount is not None}"
    )

    print(
        f"Property value extracted: "
        f"{data.loan_information.property_value is not None}"
    )

    print(
        f"Gift value extracted: "
        f"{data.gift_information.cash_or_market_value is not None}"
    )

    return data


# -------------------------------------------------------------------
# Final application generation
# -------------------------------------------------------------------

def build_final_application(
    page_one_data: PageOneData,
    financial_data: FinancialInformation,
    page_three_data: PageThreeData,
) -> LoanApplication:
    """
    Combine all validated extraction sections into one final
    LoanApplication Pydantic model.
    """

    total_assets = (
        float(
            financial_data
            .asset_information
            .total_assets
        )
        if (
            financial_data
            .asset_information
            .total_assets
            is not None
        )
        else None
    )

    return LoanApplication(
        borrower_information=(
            page_one_data.borrower_information
        ),
        contact_information=(
            page_one_data.contact_information
        ),
        address_information=(
            page_one_data.address_information
        ),
        employment_information=(
            page_one_data.employment_information
        ),
        income_information=(
            page_one_data.income_information
        ),
        assets=(
            financial_data
            .asset_information
            .assets
        ),
        total_assets=total_assets,
        other_assets_present=(
            financial_data
            .other_asset_information
            .other_assets_present
        ),
        other_assets=(
            financial_data
            .other_asset_information
            .other_assets
        ),
        liabilities=(
            financial_data
            .liability_information
            .liabilities
        ),
        liability_summary=(
            financial_data.liability_summary
        ),
        real_estate_information=(
            page_three_data
            .real_estate_information
        ),
        loan_information=(
            page_three_data.loan_information
        ),
        property_details=(
            page_three_data.property_details
        ),
        gift_information=(
            page_three_data.gift_information
        ),
    )


def process_final_application(
    page_one_data: PageOneData,
    financial_data: FinancialInformation,
    page_three_data: PageThreeData,
) -> LoanApplication:
    """Build, validate, and save the final loan application."""

    print(
        "\nBuilding final LoanApplication JSON..."
    )

    application = build_final_application(
        page_one_data=page_one_data,
        financial_data=financial_data,
        page_three_data=page_three_data,
    )

    generated_path = save_json_output(
        data=application,
        output_path=FINAL_OUTPUT_PATH,
    )

    print(
        "Final LoanApplication validation completed."
    )

    print(
        f"Final JSON saved: {generated_path}"
    )

    return application


# -------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------

def main() -> None:
    """
    Run the mortgage PDF-to-JSON extraction pipeline.

    Output files:
        output/raw_ocr_output.json
        output/page_one_output.json
        output/financial_output.json
        output/page_three_output.json
        output/loan_application.json
    """

    # False means:
    #     load raw_ocr_output.json and skip PaddleOCR.
    #
    # True means:
    #     render and OCR the PDF again.
    force_ocr = False

    pages = get_ocr_pages(
        force_ocr=force_ocr
    )

    print(
        f"\nOCR pages available: {len(pages)}"
    )

    for page in pages:
        print(
            f"Page {page.page_number}: "
            f"status={page.extraction_source}, "
            f"text_elements={len(page.text_elements)}, "
            f"average_confidence="
            f"{page.average_confidence}"
        )

    page_one = get_required_page(
        pages=pages,
        page_number=1,
    )

    page_two = get_required_page(
        pages=pages,
        page_number=2,
    )

    page_three = get_required_page(
        pages=pages,
        page_number=3,
    )

    page_one_data = process_page_one(
        page_one=page_one
    )

    financial_data = (
        process_financial_information(
            page_two=page_two,
            page_three=page_three,
        )
    )

    page_three_data = process_page_three(
        page_three=page_three
    )

    final_application = (
        process_final_application(
            page_one_data=page_one_data,
            financial_data=financial_data,
            page_three_data=page_three_data,
        )
    )

    print("\nFinal extraction summary:")

    print(
        f"Assets: "
        f"{len(final_application.assets)}"
    )

    print(
        f"Liabilities: "
        f"{len(final_application.liabilities)}"
    )

    print(
        f"Loan amount extracted: "
        f"{final_application.loan_information.loan_amount is not None}"
    )

    print(
        "\nMortgage PDF-to-JSON pipeline completed."
    )


if __name__ == "__main__":
    main()