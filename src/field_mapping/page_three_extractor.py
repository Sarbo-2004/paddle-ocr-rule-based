import re
from decimal import Decimal

from src.field_mapping.control_group_extractor import (
    ControlGroupExtractor,
)
from src.field_mapping.text_index import OCRTextIndex
from src.normalization import (
    clean_text,
    normalize_currency,
    normalize_integer,
)
from src.schemas import (
    DocumentPage,
    GiftGrantInformation,
    LoanInformation,
    PageThreeData,
    PropertyDetails,
    RealEstateInformation,
    TextElement,
)


CONTROL_CONFIG_PATH = "config/control_fields.yaml"


def value_after_prefix(
    text: str,
    prefixes: list[str],
) -> str | None:
    """
    Extract a value appearing in the same OCR element as its label.

    Examples:
        "State OH" -> "OH"
        "ZIP 43081" -> "43081"
        "County Franklin" -> "Franklin"
    """

    normalized_text = " ".join(
        text.strip().split()
    )

    for prefix in prefixes:
        pattern = (
            rf"^{re.escape(prefix)}"
            rf"\s*[:\-]?\s*(.+)$"
        )

        match = re.match(
            pattern,
            normalized_text,
            flags=re.IGNORECASE,
        )

        if match:
            return clean_text(
                match.group(1)
            )

    return None


def find_combined_value(
    index: OCRTextIndex,
    prefixes: list[str],
) -> tuple[str | None, TextElement | None]:
    """Find an OCR element containing both a label and its value."""

    for element in index.elements:
        value = value_after_prefix(
            text=element.text,
            prefixes=prefixes,
        )

        if value is not None:
            return value, element

    return None, None


def normalized_exact_text(
    value: str,
) -> str:
    """Normalize OCR text for exact comparisons."""

    return " ".join(
        value.strip()
        .lower()
        .replace(":", " ")
        .split()
    )


def find_exact_element(
    index: OCRTextIndex,
    labels: list[str],
) -> TextElement | None:
    """Find an OCR element exactly matching one of the labels."""

    normalized_labels = {
        normalized_exact_text(label)
        for label in labels
    }

    for element in index.elements:
        if (
            normalized_exact_text(element.text)
            in normalized_labels
        ):
            return element

    return None


def extract_numeric_value_on_right(
    index: OCRTextIndex,
    label_text: str,
    maximum_horizontal_gap: float = 500.0,
    vertical_tolerance: float = 35.0,
) -> str | None:
    """
    Find a numeric OCR element positioned to the right of a label.

    This function is used for values such as the loan amount. Property
    value uses a stricter extractor because a nearby ZIP code could
    otherwise be selected.
    """

    label_element = index.find_containing_text(
        label_text
    )

    if label_element is None:
        return None

    label_box = label_element.bounding_box

    label_center_y = (
        label_box.y1 + label_box.y2
    ) / 2

    candidates: list[
        tuple[float, TextElement]
    ] = []

    for element in index.elements:
        if element is label_element:
            continue

        amount = normalize_currency(
            element.text
        )

        if amount is None:
            continue

        element_box = element.bounding_box

        element_center_y = (
            element_box.y1 + element_box.y2
        ) / 2

        horizontal_gap = (
            element_box.x1 - label_box.x2
        )

        vertical_difference = abs(
            element_center_y - label_center_y
        )

        if horizontal_gap < -10:
            continue

        if horizontal_gap > maximum_horizontal_gap:
            continue

        if vertical_difference > vertical_tolerance:
            continue

        distance = (
            horizontal_gap
            + vertical_difference * 2
        )

        candidates.append(
            (
                distance,
                element,
            )
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda candidate: candidate[0]
    )

    return candidates[0][1].text


def extract_real_estate_information(
    index: OCRTextIndex,
) -> RealEstateInformation:
    """
    Extract real-estate ownership information.

    The current form contains an explicit sentence stating that the
    borrower does not own real estate.
    """

    no_real_estate_element = (
        index.find_containing_text(
            "I do not own any real estate"
        )
    )

    if no_real_estate_element is not None:
        return RealEstateInformation(
            owns_real_estate=False,
            property_count=0,
        )

    property_section = index.find_containing_text(
        "3a. Property You Own"
    )

    if property_section is not None:
        return RealEstateInformation(
            owns_real_estate=True,
            property_count=None,
        )

    return RealEstateInformation(
        owns_real_estate=None,
        property_count=None,
    )


def extract_property_street(
    index: OCRTextIndex,
) -> str | None:
    """Extract the subject property's street address."""

    address_label = index.find_containing_text(
        "Property Address Street"
    )

    if address_label is None:
        address_label = index.find_containing_text(
            "Property Address"
        )

    if address_label is None:
        return None

    right_element = index.nearest_right(
        anchor=address_label,
        maximum_horizontal_gap=700,
        vertical_tolerance=40,
    )

    if right_element is not None:
        return clean_text(
            right_element.text
        )

    below_element = index.nearest_below(
        anchor=address_label,
        maximum_vertical_gap=60,
        horizontal_tolerance=250,
    )

    if below_element is not None:
        return clean_text(
            below_element.text
        )

    return None


def extract_property_city(
    index: OCRTextIndex,
) -> str | None:
    """Extract the subject property's city."""

    city_labels = [
        element
        for element in index.elements
        if normalized_exact_text(
            element.text
        )
        == "city"
    ]

    if city_labels:
        city_element = index.nearest_right(
            anchor=city_labels[0],
            maximum_horizontal_gap=350,
            vertical_tolerance=40,
        )

        if city_element is not None:
            city_value = clean_text(
                city_element.text
            )

            if city_value is not None:
                return city_value.title()

    city_value, _ = find_combined_value(
        index=index,
        prefixes=["City"],
    )

    return clean_text(
        city_value
    )


def extract_property_value(
    index: OCRTextIndex,
) -> Decimal | None:
    """
    Extract the property value from the Property Value row.

    A candidate must look like a financial amount containing two
    decimal digits. This prevents the ZIP code 43081 from being
    interpreted as the property value.
    """

    label = find_exact_element(
        index=index,
        labels=["Property Value"],
    )

    if label is None:
        label_match = index.find_best_label(
            labels=["Property Value"],
            minimum_similarity=95.0,
        )

        if label_match is None:
            return None

        label = label_match.element

    label_box = label.bounding_box

    label_center_y = (
        label_box.y1 + label_box.y2
    ) / 2

    candidates: list[
        tuple[float, Decimal]
    ] = []

    for element in index.elements:
        if element is label:
            continue

        text = clean_text(
            element.text
        )

        if text is None:
            continue

        # Require a monetary-looking amount.
        # Examples:
        #     107,000.00
        #     $107,000.00
        #
        # A plain integer such as 43081 is rejected.
        monetary_match = re.search(
            r"\$?\s*\d[\d,]*\.\d{2}",
            text,
        )

        if monetary_match is None:
            continue

        value = normalize_currency(
            monetary_match.group(0)
        )

        if value is None:
            continue

        element_box = element.bounding_box

        element_center_y = (
            element_box.y1 + element_box.y2
        ) / 2

        horizontal_gap = (
            element_box.x1 - label_box.x2
        )

        vertical_difference = abs(
            element_center_y - label_center_y
        )

        same_row = (
            -10
            <= horizontal_gap
            <= 800
            and vertical_difference <= 40
        )

        directly_below = (
            label_box.y2 - 5
            <= element_box.y1
            <= label_box.y2 + 80
            and abs(
                element_box.x1
                - label_box.x1
            )
            <= 250
        )

        if not (
            same_row
            or directly_below
        ):
            continue

        distance = min(
            max(
                0.0,
                horizontal_gap,
            )
            + vertical_difference * 2,
            abs(
                element_box.y1
                - label_box.y2
            )
            + abs(
                element_box.x1
                - label_box.x1
            )
            * 0.25,
        )

        candidates.append(
            (
                distance,
                value,
            )
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda candidate: candidate[0]
    )

    return candidates[0][1]


def extract_gift_type(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract the actual gift type from the gift/grant table row.

    Exact row values are accepted. The table header listing all allowed
    gift types is rejected automatically because it is not an exact
    match.
    """

    supported_values = {
        "cash gift": "Cash Gift",
        "gift of equity": "Gift of Equity",
        "grant": "Grant",
    }

    exact_candidates: list[
        TextElement
    ] = []

    for element in index.elements:
        normalized_text = (
            normalized_exact_text(
                element.text
            )
        )

        if normalized_text in supported_values:
            exact_candidates.append(
                element
            )

    if not exact_candidates:
        return None

    # If there are repeated exact values, the actual row value should
    # occur lower on the page than headings or explanatory text.
    exact_candidates.sort(
        key=lambda element: (
            element.bounding_box.y1,
            element.bounding_box.x1,
        )
    )

    selected_element = (
        exact_candidates[-1]
    )

    normalized_value = normalized_exact_text(
        selected_element.text
    )

    return supported_values[
        normalized_value
    ]


def extract_gift_value(
    index: OCRTextIndex,
    gift_source_element: TextElement | None,
) -> str | None:
    """
    Extract the gift/grant monetary value.

    The value is first searched relative to the gift-table header. If
    that fails, it is searched on the same row as the gift source.
    """

    raw_gift_value = (
        extract_numeric_value_on_right(
            index=index,
            label_text="Cash or Market Value",
            maximum_horizontal_gap=600,
            vertical_tolerance=90,
        )
    )

    if normalize_currency(
        raw_gift_value
    ) is not None:
        return raw_gift_value

    if gift_source_element is None:
        return None

    source_center_y = (
        gift_source_element.bounding_box.y1
        + gift_source_element.bounding_box.y2
    ) / 2

    candidates = [
        element
        for element in index.elements
        if (
            element.bounding_box.x1
            > gift_source_element.bounding_box.x2
            and abs(
                (
                    element.bounding_box.y1
                    + element.bounding_box.y2
                )
                / 2
                - source_center_y
            )
            <= 35
            and normalize_currency(
                element.text
            )
            is not None
        )
    ]

    candidates.sort(
        key=lambda element: (
            element.bounding_box.x1
        )
    )

    if not candidates:
        return None

    return candidates[-1].text


def extract_page_three(
    page: DocumentPage,
) -> PageThreeData:
    """
    Extract and validate Page 3 mortgage information.

    Checkbox and radio-button fields use the generic YAML-configured
    ControlGroupExtractor.
    """

    if page.page_number != 3:
        raise ValueError(
            f"Page 3 extractor received "
            f"Page {page.page_number}."
        )

    if page.extraction_source != "paddleocr":
        raise ValueError(
            "Page 3 must complete PaddleOCR "
            "before field extraction."
        )

    index = OCRTextIndex(
        page.text_elements
    )

    control_extractor = ControlGroupExtractor(
        config_path=CONTROL_CONFIG_PATH,
    )

    # ----------------------------------------------------------------
    # Generic checkbox and radio extraction
    # ----------------------------------------------------------------

    loan_purpose_result = (
        control_extractor.extract(
            field_name="loan_purpose",
            page=page,
            use_visual_fallback=True,
        )
    )

    occupancy_result = (
        control_extractor.extract(
            field_name="occupancy_type",
            page=page,
            use_visual_fallback=True,
        )
    )

    mixed_use_result = (
        control_extractor.extract(
            field_name="mixed_use_property",
            page=page,
            use_visual_fallback=True,
        )
    )

    manufactured_home_result = (
        control_extractor.extract(
            field_name="manufactured_home",
            page=page,
            use_visual_fallback=True,
        )
    )

    gift_deposited_result = (
        control_extractor.extract(
            field_name="gift_deposited",
            page=page,
            use_visual_fallback=True,
        )
    )

    # ----------------------------------------------------------------
    # Real-estate ownership
    # ----------------------------------------------------------------

    real_estate_information = (
        extract_real_estate_information(
            index
        )
    )

    # ----------------------------------------------------------------
    # Loan and property information
    # ----------------------------------------------------------------

    raw_loan_amount = (
        extract_numeric_value_on_right(
            index=index,
            label_text="Loan Amount",
            maximum_horizontal_gap=600,
            vertical_tolerance=45,
        )
    )

    property_street = (
        extract_property_street(
            index
        )
    )

    property_city = extract_property_city(
        index
    )

    property_state, _ = find_combined_value(
        index=index,
        prefixes=["State"],
    )

    property_zip, _ = find_combined_value(
        index=index,
        prefixes=["ZIP"],
    )

    property_county, _ = find_combined_value(
        index=index,
        prefixes=["County"],
    )

    number_of_units_element = (
        index.find_containing_text(
            "Number of Units"
        )
    )

    property_value = extract_property_value(
        index
    )

    loan_information = LoanInformation(
        loan_amount=normalize_currency(
            raw_loan_amount
        ),
        loan_purpose=(
            loan_purpose_result.value
        ),
        property_street=clean_text(
            property_street
        ),
        property_city=clean_text(
            property_city
        ),
        property_state=clean_text(
            property_state
        ),
        property_zip=clean_text(
            property_zip
        ),
        property_county=clean_text(
            property_county
        ),
        occupancy_type=(
            occupancy_result.value
        ),
        number_of_units=normalize_integer(
            (
                number_of_units_element.text
                if number_of_units_element
                else None
            )
        ),
        property_value=property_value,
    )

    # ----------------------------------------------------------------
    # Additional property details
    # ----------------------------------------------------------------

    property_details = PropertyDetails(
        mixed_use_property=(
            mixed_use_result.value
        ),
        manufactured_home=(
            manufactured_home_result.value
        ),
    )

    # ----------------------------------------------------------------
    # Gift/grant table
    # ----------------------------------------------------------------

    gift_type = extract_gift_type(
        index
    )

    gift_source_element = (
        index.find_containing_text(
            "Parent"
        )
    )

    raw_gift_value = extract_gift_value(
        index=index,
        gift_source_element=(
            gift_source_element
        ),
    )

    gift_information = GiftGrantInformation(
        gift_type=gift_type,
        deposited=(
            gift_deposited_result.value
        ),
        source=(
            clean_text(
                gift_source_element.text
            )
            if gift_source_element
            else None
        ),
        cash_or_market_value=(
            normalize_currency(
                raw_gift_value
            )
        ),
    )

    return PageThreeData(
        real_estate_information=(
            real_estate_information
        ),
        loan_information=(
            loan_information
        ),
        property_details=(
            property_details
        ),
        gift_information=(
            gift_information
        ),
    )