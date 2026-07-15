from decimal import Decimal
from statistics import median
import re
from src.field_mapping.text_index import OCRTextIndex
from src.normalization import (
    clean_text,
    normalize_currency,
)
from src.schemas import (
    Asset,
    AssetInformation,
    DocumentPage,
    FinancialInformation,
    Liability,
    LiabilityInformation,
    LiabilitySummary,
    OtherAssetInformation,
    TextElement,
)
from decimal import Decimal

ASSET_ACCOUNT_TYPES = {
    "checking",
    "savings",
    "money market",
    "certificate of deposit",
    "mutual fund",
    "stocks",
    "bonds",
    "retirement",
    "trust account",
}

LIABILITY_ACCOUNT_TYPES = {
    "installment",
    "revolving",
    "lease",
    "open 30-day",
    "other",
    "other - collections",
}


def normalize_lookup_text(value: str) -> str:
    """Normalize OCR text for deterministic comparisons."""

    return " ".join(
        value.strip()
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .split()
    )


def element_center_x(element: TextElement) -> float:
    """Return the horizontal centre of an OCR element."""

    box = element.bounding_box
    return (box.x1 + box.x2) / 2


def element_center_y(element: TextElement) -> float:
    """Return the vertical centre of an OCR element."""

    box = element.bounding_box
    return (box.y1 + box.y2) / 2


def find_required_element(
    index: OCRTextIndex,
    text: str,
) -> TextElement:
    """
    Find a required OCR element.

    Raises a clear error when a required table header is missing.
    """

    element = index.find_containing_text(text)

    if element is None:
        raise ValueError(
            f"Required OCR text was not found: {text}"
        )

    return element


def derive_column_boundaries(
    header_elements: list[TextElement],
) -> list:
    """
    Derive boundaries between table columns using header centres.

    For example, if four header centres are:

        200, 600, 1050, 1450

    the generated boundaries are the midpoints:

        400, 825, 1250
    """

    if len(header_elements) < 2:
        raise ValueError(
            "At least two table headers are required."
        )

    ordered_headers = sorted(
        header_elements,
        key=element_center_x,
    )

    header_centres = [
        element_center_x(element)
        for element in ordered_headers
    ]

    return [
        (
            header_centres[index]
            + header_centres[index + 1]
        )
        / 2
        for index in range(
            len(header_centres) - 1
        )
    ]


def assign_column(
    element: TextElement,
    boundaries: list[float],
) -> int:
    """Assign an OCR element to a table column."""

    centre_x = element_center_x(element)

    for column_index, boundary in enumerate(
        boundaries
    ):
        if centre_x < boundary:
            return column_index

    return len(boundaries)


def find_account_type_rows(
    elements: list[TextElement],
    accepted_types: set[str],
    start_y: float,
    end_y: float,
) -> list:
    """
    Find account-type elements that identify table rows.
    """

    row_anchors: list[TextElement] = []

    for element in elements:
        normalized_text = normalize_lookup_text(
            element.text
        )

        if not (
            start_y
            <= element.bounding_box.y1
            < end_y
        ):
            continue

        if normalized_text in accepted_types:
            row_anchors.append(element)

    return sorted(
        row_anchors,
        key=lambda element: element.bounding_box.y1,
    )


def build_row_bands(
    row_anchors: list[TextElement],
    section_end_y: float,
    section_start_y: float | None = None,
) -> list[tuple[TextElement, float, float]]:
    """
    Create non-overlapping vertical bands for table rows.

    Boundaries between adjacent rows are calculated using the midpoint
    between their vertical centres. This prevents an OCR element from
    being assigned to two rows.

    The final row continues until section_end_y, allowing multiline
    values in the last row to be included.
    """

    if not row_anchors:
        return []

    ordered_anchors = sorted(
        row_anchors,
        key=element_center_y,
    )

    anchor_centres = [
        element_center_y(anchor)
        for anchor in ordered_anchors
    ]

    row_bands: list[
        tuple[TextElement, float, float]
    ] = []

    for index, anchor in enumerate(
        ordered_anchors
    ):
        if index == 0:
            row_start = (
                section_start_y
                if section_start_y is not None
                else anchor.bounding_box.y1 - 5
            )
        else:
            row_start = (
                anchor_centres[index - 1]
                + anchor_centres[index]
            ) / 2

        if index + 1 < len(ordered_anchors):
            row_end = (
                anchor_centres[index]
                + anchor_centres[index + 1]
            ) / 2
        else:
            row_end = section_end_y

        row_bands.append(
            (
                anchor,
                row_start,
                row_end,
            )
        )

    return row_bands


def elements_in_row(
    elements: list[TextElement],
    row_start: float,
    row_end: float,
) -> list:
    """Return OCR elements inside one table-row band."""

    return sorted(
        [
            element
            for element in elements
            if (
                element_center_y(element)
                >= row_start
                and element_center_y(element)
                < row_end
            )
        ],
        key=lambda element: (
            element_center_x(element),
            element.bounding_box.y1,
        ),
    )


def group_row_by_columns(
    row_elements: list[TextElement],
    boundaries: list[float],
) -> dict[int, list[TextElement]]:
    """Group table-row elements into derived columns."""

    column_count = len(boundaries) + 1

    grouped_columns = {
        column_index: []
        for column_index in range(column_count)
    }

    for element in row_elements:
        column_index = assign_column(
            element=element,
            boundaries=boundaries,
        )

        grouped_columns[column_index].append(
            element
        )

    for column_elements in grouped_columns.values():
        column_elements.sort(
            key=lambda element: (
                element.bounding_box.y1,
                element.bounding_box.x1,
            )
        )

    return grouped_columns


def join_column_text(
    elements: list[TextElement],
    ignored_values: set[str] | None = None,
) -> str | None:
    """Join meaningful OCR elements in one table cell."""

    ignored_values = ignored_values or set()

    values = []

    for element in elements:
        text = clean_text(element.text)

        if text is None:
            continue

        if normalize_lookup_text(text) in ignored_values:
            continue

        values.append(text)

    if not values:
        return None

    return " ".join(values)


def extract_assets(
    page_two: DocumentPage,
) -> AssetInformation:
    """Extract the asset table from Page 2."""

    index = OCRTextIndex(page_two.text_elements)

    account_type_header = find_required_element(
        index,
        "Account Type - use list above",
    )

    financial_institution_header = (
        find_required_element(
            index,
            "Financial Institution",
        )
    )

    account_number_header = find_required_element(
        index,
        "Account Number",
    )

    market_value_header = find_required_element(
        index,
        "Cash or Market Value",
    )

    total_label = find_required_element(
        index,
        "Provide TOTAL Amount Here",
    )

    boundaries = derive_column_boundaries(
        [
            account_type_header,
            financial_institution_header,
            account_number_header,
            market_value_header,
        ]
    )

    row_anchors = find_account_type_rows(
        elements=page_two.text_elements,
        accepted_types=ASSET_ACCOUNT_TYPES,
        start_y=account_type_header.bounding_box.y2,
        end_y=total_label.bounding_box.y1,
    )

    row_bands = build_row_bands(
    row_anchors=row_anchors,
    section_start_y=(
        account_type_header.bounding_box.y2
    ),
    section_end_y=(
        total_label.bounding_box.y1
    ),
)

    assets: list[Asset] = []

    for _, row_start, row_end in row_bands:
        row_elements = elements_in_row(
            elements=page_two.text_elements,
            row_start=row_start,
            row_end=row_end,
        )

        columns = group_row_by_columns(
            row_elements=row_elements,
            boundaries=boundaries,
        )

        account_type = join_column_text(
            columns[0]
        )

        institution = join_column_text(
            columns[1]
        )

        account_number = join_column_text(
            columns[2]
        )

        market_value_text = join_column_text(
            columns[3],
            ignored_values={"$", "s"},
        )

        market_value = normalize_currency(
            market_value_text
        )

        if (
            account_type is None
            or market_value is None
        ):
            continue

        assets.append(
            Asset(
                account_type=account_type,
                financial_institution=institution,
                account_number=account_number,
                market_value=market_value,
            )
        )

    total_candidates = [
        element
        for element in page_two.text_elements
        if (
            abs(
                element_center_y(element)
                - element_center_y(total_label)
            )
            <= 20
            and element.bounding_box.x1
            > total_label.bounding_box.x2
        )
    ]

    total_candidates.sort(
        key=element_center_x,
    )

    total_text = join_column_text(
        total_candidates,
        ignored_values={"$", "s"},
    )

    total_assets = normalize_currency(
        total_text
    )

    return AssetInformation(
        assets=assets,
        total_assets=total_assets,
    )

def find_element_in_vertical_region(
    elements: list[TextElement],
    search_text: str,
    start_y: float,
    end_y: float,
) -> TextElement:
    """
    Find an OCR element containing search_text inside a specific
    vertical page region.

    This avoids confusing repeated asset and liability table headers.
    """

    normalized_search_text = normalize_lookup_text(
        search_text
    )

    candidates = [
        element
        for element in elements
        if (
            element.bounding_box.y1 >= start_y
            and element.bounding_box.y2 <= end_y
            and normalized_search_text
            in normalize_lookup_text(element.text)
        )
    ]

    if not candidates:
        raise ValueError(
            f"Required OCR text '{search_text}' was not found "
            f"between y={start_y} and y={end_y}."
        )

    candidates.sort(
        key=lambda element: (
            element.bounding_box.y1,
            element.bounding_box.x1,
        )
    )

    return candidates[0]

def get_liability_headers(
    page_two: DocumentPage,
) -> list:
    """
    Get liability-table headers only from the 2c liabilities section.

    Page 2 also contains an asset table with similar header names.
    Therefore, the search is restricted to the vertical region after
    the liabilities section heading.
    """

    index = OCRTextIndex(
        page_two.text_elements
    )

    liability_section = find_required_element(
        index,
        "2c. Liabilities",
    )

    borrower_footer = index.find_containing_text(
        "Borrower Name"
    )

    region_start_y = (
        liability_section.bounding_box.y2
    )

    region_end_y = (
        borrower_footer.bounding_box.y1
        if borrower_footer is not None
        else float("inf")
    )

    account_type_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="Account Type -",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    company_name_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="Company Name",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    # This now selects the liability Account Number header rather
    # than the earlier asset-table Account Number header.
    account_number_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="Account Number",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    unpaid_balance_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="Unpaid Balance",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    paid_before_closing_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="To be paid off at",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    monthly_payment_header = (
        find_element_in_vertical_region(
            elements=page_two.text_elements,
            search_text="Monthly Payment",
            start_y=region_start_y,
            end_y=region_end_y,
        )
    )

    return [
        account_type_header,
        company_name_header,
        account_number_header,
        unpaid_balance_header,
        paid_before_closing_header,
        monthly_payment_header,
    ]


def derive_page_three_offset(
    page_two_anchors: list[TextElement],
    page_three_anchors: list[TextElement],
) -> float:
    """
    Derive the horizontal table shift between Pages 2 and 3.

    The continuation table on Page 3 may have a different left margin.
    We calculate the shift from account-type row anchors instead of
    hardcoding it.
    """

    if not page_two_anchors or not page_three_anchors:
        return 0.0

    page_two_x_positions = [
        anchor.bounding_box.x1
        for anchor in page_two_anchors
    ]

    page_three_x_positions = [
        anchor.bounding_box.x1
        for anchor in page_three_anchors
    ]

    return (
        median(page_three_x_positions)
        - median(page_two_x_positions)
    )


def shift_boundaries(
    boundaries: list[float],
    horizontal_offset: float,
) -> list:
    """Shift table-column boundaries for a continuation page."""

    return [
        boundary + horizontal_offset
        for boundary in boundaries
    ]


def checkbox_is_selected(
    elements: list[TextElement],
) -> bool:
    """
    Determine whether the paid-before-closing checkbox is selected.

    Empty checkbox OCR representations are not considered selected.
    """

    selected_markers = {
        "☑",
        "☒",
        "■",
        "●",
        "◉",
        "[x]",
    }

    for element in elements:
        normalized_text = normalize_lookup_text(
            element.text
        )

        if normalized_text in selected_markers:
            return True

    return False

def normalize_table_currency(
    elements: list[TextElement],
    blank_as_zero: bool = False,
) -> Decimal | None:
    """
    Extract a monetary value from table-cell OCR elements.

    A valid financial table amount must contain:
        - a decimal point followed by two digits; or
        - a dollar sign and digits.

    This prevents unrelated page numbers such as '3' from becoming
    Decimal('3.00').
    """

    monetary_candidates: list[
        tuple[float, Decimal]
    ] = []

    for element in elements:
        text = clean_text(
            element.text
        )

        if text is None:
            continue

        has_decimal_amount = bool(
            re.search(
                r"\d[\d,]*\.\d{2}",
                text,
            )
        )

        has_dollar_amount = bool(
            re.search(
                r"\$\s*\d",
                text,
            )
        )

        if not (
            has_decimal_amount
            or has_dollar_amount
        ):
            continue

        amount = normalize_currency(
            text
        )

        if amount is None:
            continue

        # Prefer the right-most monetary value in the table cell.
        monetary_candidates.append(
            (
                element.bounding_box.x1,
                amount,
            )
        )

    if not monetary_candidates:
        return (
            Decimal("0.00")
            if blank_as_zero
            else None
        )

    monetary_candidates.sort(
        key=lambda candidate: (
            candidate[0]
        )
    )

    return monetary_candidates[-1][1]
def create_liability_from_columns(
    columns: dict[int, list[TextElement]],
) -> Liability | None:
    """
    Create one validated Liability from grouped OCR columns.
    """

    account_type = join_column_text(
        columns[0],
        ignored_values={
            "$",
            "s",
            "口",
            "o",
        },
    )

    company_name = join_column_text(
        columns[1],
        ignored_values={
            "$",
            "s",
            "口",
        },
    )

    account_number = join_column_text(
        columns[2],
        ignored_values={
            "$",
            "s",
            "口",
            "o",
        },
    )

    unpaid_balance_text = join_column_text(
        columns[3],
        ignored_values={
            "$",
            "s",
        },
    )

    monthly_payment_text = join_column_text(
        columns[5],
        ignored_values={
            "$",
            "s",
        },
    )

    unpaid_balance = normalize_currency(
        unpaid_balance_text
    )

    monthly_payment = normalize_currency(
        monthly_payment_text
    )

    if (
        account_type is None
        or company_name is None
        or unpaid_balance is None
    ):
        return None

    return Liability(
        account_type=account_type,
        company_name=company_name,
        account_number=account_number,
        unpaid_balance=unpaid_balance,
        monthly_payment=(
            monthly_payment
            if monthly_payment is not None
            else Decimal("0.00")
        ),
        paid_before_closing=checkbox_is_selected(
            columns[4]
        ),
    )


def extract_page_two_liabilities(
    page_two: DocumentPage,
    boundaries: list[float],
    header_elements: list[TextElement],
) -> tuple[list[Liability], list[TextElement]]:
    """Extract liability rows appearing on Page 2."""

    table_start_y = max(
        element.bounding_box.y2
        for element in header_elements
    )

    # Stop before borrower/footer information.
    footer_element = OCRTextIndex(
        page_two.text_elements
    ).find_containing_text("Borrower Name")

    table_end_y = (
        footer_element.bounding_box.y1
        if footer_element is not None
        else float("inf")
    )

    row_anchors = find_account_type_rows(
        elements=page_two.text_elements,
        accepted_types=LIABILITY_ACCOUNT_TYPES,
        start_y=table_start_y,
        end_y=table_end_y,
    )

    row_bands = build_row_bands(
    row_anchors=row_anchors,
    section_start_y=table_start_y,
    section_end_y=table_end_y,
)

    liabilities = []

    for _, row_start, row_end in row_bands:
        row_elements = elements_in_row(
            elements=page_two.text_elements,
            row_start=row_start,
            row_end=row_end,
        )

        columns = group_row_by_columns(
            row_elements=row_elements,
            boundaries=boundaries,
        )

        liability = create_liability_from_columns(
            columns
        )

        if liability is not None:
            liabilities.append(liability)

    return liabilities, row_anchors


def extract_page_three_liabilities(
    page_three: DocumentPage,
    page_two_boundaries: list[float],
    page_two_row_anchors: list[TextElement],
) -> list:
    """
    Extract continuation liability rows from the top of Page 3.

    Extraction stops at:
        2d. Other Liabilities and Expenses
    """

    index = OCRTextIndex(page_three.text_elements)

    section_end = find_required_element(
        index,
        "2d. Other Liabilities and Expenses",
    )

    row_anchors = find_account_type_rows(
        elements=page_three.text_elements,
        accepted_types=LIABILITY_ACCOUNT_TYPES,
        start_y=0,
        end_y=section_end.bounding_box.y1,
    )

    horizontal_offset = derive_page_three_offset(
        page_two_anchors=page_two_row_anchors,
        page_three_anchors=row_anchors,
    )

    page_three_boundaries = shift_boundaries(
        boundaries=page_two_boundaries,
        horizontal_offset=horizontal_offset,
    )

    row_bands = build_row_bands(
    row_anchors=row_anchors,
    section_start_y=0.0,
    section_end_y=(
        section_end.bounding_box.y1
    ),
)

    liabilities = []

    for _, row_start, row_end in row_bands:
        row_elements = elements_in_row(
            elements=page_three.text_elements,
            row_start=row_start,
            row_end=row_end,
        )

        columns = group_row_by_columns(
            row_elements=row_elements,
            boundaries=page_three_boundaries,
        )

        liability = create_liability_from_columns(
            columns
        )

        if liability is not None:
            liabilities.append(liability)

    return liabilities


def calculate_liability_summary(
    liabilities: list[Liability],
) -> LiabilitySummary:
    """Calculate financial totals from extracted liability rows."""

    total_unpaid_balance = sum(
        (
            liability.unpaid_balance
            for liability in liabilities
            if liability.unpaid_balance is not None
        ),
        start=Decimal("0.00"),
    )

    total_monthly_payment = sum(
        (
            liability.monthly_payment
            for liability in liabilities
            if liability.monthly_payment is not None
        ),
        start=Decimal("0.00"),
    )

    return LiabilitySummary(
        total_unpaid_balance=total_unpaid_balance,
        total_monthly_debt_payment=(
            total_monthly_payment
        ),
    )


def extract_other_assets_status(
    page_two: DocumentPage,
) -> OtherAssetInformation:
    """
    Extract the Other Assets section state.

    The current document marks this section as not applicable.
    """

    index = OCRTextIndex(page_two.text_elements)

    section_header = index.find_containing_text(
        "2b. Other Assets and Credits You Have"
    )

    if section_header is None:
        return OtherAssetInformation(
            other_assets_present=None,
            other_assets=[],
        )

    does_not_apply_candidates = [
        element
        for element in page_two.text_elements
        if (
            element.bounding_box.y1
            >= section_header.bounding_box.y1 - 10
            and element.bounding_box.y1
            <= section_header.bounding_box.y2 + 30
            and "does not apply"
            in normalize_lookup_text(element.text)
        )
    ]

    if does_not_apply_candidates:
        return OtherAssetInformation(
            other_assets_present=False,
            other_assets=[],
        )

    return OtherAssetInformation(
        other_assets_present=True,
        other_assets=[],
    )


def extract_financial_information(
    page_two: DocumentPage,
    page_three: DocumentPage,
) -> FinancialInformation:
    """
    Extract assets and cross-page liabilities.

    Pages must already have completed PaddleOCR.
    """

    if page_two.page_number != 2:
        raise ValueError(
            f"Expected Page 2, received Page "
            f"{page_two.page_number}."
        )

    if page_three.page_number != 3:
        raise ValueError(
            f"Expected Page 3, received Page "
            f"{page_three.page_number}."
        )

    if (
        page_two.extraction_source != "paddleocr"
        or page_three.extraction_source != "paddleocr"
    ):
        raise ValueError(
            "Pages 2 and 3 must complete PaddleOCR "
            "before financial extraction."
        )

    asset_information = extract_assets(
        page_two
    )

    liability_headers = get_liability_headers(
        page_two
    )

    liability_boundaries = derive_column_boundaries(
        liability_headers
    )

    (
        page_two_liabilities,
        page_two_row_anchors,
    ) = extract_page_two_liabilities(
        page_two=page_two,
        boundaries=liability_boundaries,
        header_elements=liability_headers,
    )

    page_three_liabilities = (
        extract_page_three_liabilities(
            page_three=page_three,
            page_two_boundaries=(
                liability_boundaries
            ),
            page_two_row_anchors=(
                page_two_row_anchors
            ),
        )
    )

    liabilities = (
        page_two_liabilities
        + page_three_liabilities
    )

    liability_information = LiabilityInformation(
        liabilities=liabilities,
    )

    liability_summary = calculate_liability_summary(
        liabilities
    )

    other_asset_information = (
        extract_other_assets_status(
            page_two
        )
    )

    return FinancialInformation(
        asset_information=asset_information,
        other_asset_information=(
            other_asset_information
        ),
        liability_information=(
            liability_information
        ),
        liability_summary=liability_summary,
    )