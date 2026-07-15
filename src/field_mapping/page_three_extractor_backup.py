import re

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


EMPTY_CONTROL_MARKERS = (
    "o ",
    "○ ",
    "口 ",
    "☐ ",
    "[ ] ",
)

SELECTED_CONTROL_MARKERS = (
    "©",
    "●",
    "◉",
    "☑",
    "☒",
    "■",
    "[x]",
)


def normalize_option_text(value: str) -> str:
    """Normalize OCR option text for deterministic comparison."""

    return " ".join(
        value.strip()
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .split()
    )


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
    """Find an OCR line containing both a label and its value."""

    for element in index.elements:
        value = value_after_prefix(
            text=element.text,
            prefixes=prefixes,
        )

        if value is not None:
            return value, element

    return None, None


def extract_numeric_value_on_right(
    index: OCRTextIndex,
    label_text: str,
    maximum_horizontal_gap: float = 500.0,
    vertical_tolerance: float = 35.0,
) -> str | None:
    """
    Find a numeric OCR element positioned to the right of a label.

    Currency-symbol-only elements are ignored.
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

        if normalize_currency(element.text) is None:
            continue

        distance = (
            horizontal_gap
            + vertical_difference * 2
        )

        candidates.append(
            (distance, element)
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
    """Extract real-estate ownership status."""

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


def extract_loan_purpose(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract the selected loan purpose from PaddleOCR markers.

    In the current OCR output:
        Purchase
        O Refinance
        O Other

    The option without an empty marker is selected.
    """

    option_definitions = [
        ("Purchase", "Purchase"),
        ("Refinance", "Refinance"),
        ("Other", "Other (specify)"),
    ]

    found_options: list[
        tuple[str, str]
    ] = []

    for business_value, search_text in option_definitions:
        element = index.find_containing_text(
            search_text
        )

        if element is not None:
            found_options.append(
                (
                    business_value,
                    element.text,
                )
            )

    explicitly_selected = []
    unmarked_options = []
    unselected_count = 0

    for business_value, raw_text in found_options:
        normalized_text = normalize_option_text(
            raw_text
        )

        if normalized_text.startswith(
            SELECTED_CONTROL_MARKERS
        ):
            explicitly_selected.append(
                business_value
            )

        elif normalized_text.startswith(
            EMPTY_CONTROL_MARKERS
        ):
            unselected_count += 1

        else:
            unmarked_options.append(
                business_value
            )

    if len(explicitly_selected) == 1:
        return explicitly_selected[0]

    if (
        len(unmarked_options) == 1
        and unselected_count
        == len(found_options) - 1
    ):
        return unmarked_options[0]

    return None


def extract_occupancy_type(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract the selected occupancy type.

    PaddleOCR may place multiple options in one text element.
    """

    primary_line = index.find_containing_text(
        "Primary Residence"
    )

    investment_line = index.find_containing_text(
        "Investment Property"
    )

    fha_line = index.find_containing_text(
        "FHA Secondary Residence"
    )

    if primary_line is not None:
        normalized_text = normalize_option_text(
            primary_line.text
        )

        # Current OCR:
        # "Primary Residence O Second Home"
        #
        # Primary Residence has no empty marker, while Second Home
        # is preceded by O.
        if (
            normalized_text.startswith(
                "primary residence"
            )
            and "o second home"
            in normalized_text
        ):
            return "Primary Residence"

    if investment_line is not None:
        normalized_text = normalize_option_text(
            investment_line.text
        )

        if not normalized_text.startswith(
            EMPTY_CONTROL_MARKERS
        ):
            return "Investment Property"

    if fha_line is not None:
        normalized_text = normalize_option_text(
            fha_line.text
        )

        if not normalized_text.startswith(
            EMPTY_CONTROL_MARKERS
        ):
            # Only use this fallback when there is no clear Primary
            # Residence selection.
            if primary_line is None:
                return "FHA Secondary Residence"

    return None


def extract_no_yes_boolean(
    text: str | None,
) -> bool | None:
    """
    Interpret merged PaddleOCR text for No/Yes radio controls.

    Examples:
        "NO OYES"  -> False
        "NO O YES" -> False
        "O NO YES" -> True

    The unmarked option is treated as selected when the other option
    has an empty-circle marker.
    """

    if text is None:
        return None

    normalized_text = normalize_option_text(
        text
    )

    compact_text = re.sub(
        pattern=r"\s+",
        repl="",
        string=normalized_text,
    )

    # NO is unmarked and YES has an empty circle.
    if compact_text in {
        "nooyes",
        "no○yes",
        "no口yes",
        "no☐yes",
    }:
        return False

    # NO has an empty circle and YES is unmarked.
    if compact_text in {
        "onoyes",
        "○noyes",
        "口noyes",
        "☐noyes",
    }:
        return True

    if normalized_text == "no":
        return False

    if normalized_text == "yes":
        return True

    return None


def extract_property_details(
    index: OCRTextIndex,
) -> PropertyDetails:
    """Extract mixed-use and manufactured-home answers."""

    mixed_use_question = index.find_containing_text(
        "Mixed-Use Property"
    )

    manufactured_question = index.find_containing_text(
        "Manufactured Home"
    )

    mixed_use_answer = None
    manufactured_answer = None

    if mixed_use_question is not None:
        mixed_use_answer_element = (
            index.nearest_right(
                anchor=mixed_use_question,
                maximum_horizontal_gap=500,
                vertical_tolerance=60,
            )
        )

        if mixed_use_answer_element is None:
            candidates = [
                element
                for element in index.elements
                if (
                    element.bounding_box.y1
                    >= mixed_use_question.bounding_box.y1
                    and element.bounding_box.y1
                    <= mixed_use_question.bounding_box.y2 + 70
                    and (
                        "yes"
                        in normalize_option_text(
                            element.text
                        )
                    )
                    and (
                        "no"
                        in normalize_option_text(
                            element.text
                        )
                    )
                )
            ]

            if candidates:
                mixed_use_answer_element = (
                    candidates[0]
                )

        if mixed_use_answer_element is not None:
            mixed_use_answer = (
                extract_no_yes_boolean(
                    mixed_use_answer_element.text
                )
            )

    if manufactured_question is not None:
        candidates = [
            element
            for element in index.elements
            if (
                element.bounding_box.y1
                >= manufactured_question.bounding_box.y1
                and element.bounding_box.y1
                <= manufactured_question.bounding_box.y2 + 70
                and (
                    "yes"
                    in normalize_option_text(
                        element.text
                    )
                )
                and (
                    "no"
                    in normalize_option_text(
                        element.text
                    )
                )
            )
        ]

        if candidates:
            manufactured_answer = (
                extract_no_yes_boolean(
                    candidates[0].text
                )
            )

    return PropertyDetails(
        mixed_use_property=mixed_use_answer,
        manufactured_home=(
            manufactured_answer
        ),
    )


def extract_deposited_status(
    index: OCRTextIndex,
) -> bool | None:
    """
    Extract the gift deposit status.

    Current PaddleOCR text:
        ODepositedNot Deposited

    Deposited has an empty marker while Not Deposited is unmarked,
    indicating that Not Deposited is selected.
    """

    element = index.find_containing_text(
        "DepositedNot Deposited"
    )

    if element is None:
        deposited_candidates = [
            current_element
            for current_element in index.elements
            if (
                "deposited"
                in normalize_option_text(
                    current_element.text
                )
            )
        ]

        if deposited_candidates:
            element = deposited_candidates[-1]

    if element is None:
        return None

    normalized_text = normalize_option_text(
        element.text
    )

    compact_text = re.sub(
        pattern=r"\s+",
        repl="",
        string=normalized_text,
    )

    if compact_text.startswith(
        (
            "odepositednotdeposited",
            "○depositednotdeposited",
            "口depositednotdeposited",
            "☐depositednotdeposited",
        )
    ):
        return False

    if (
        compact_text.startswith(
            "deposited"
        )
        and (
            "onotdeposited"
            in compact_text
            or "○notdeposited"
            in compact_text
            or "口notdeposited"
            in compact_text
        )
    ):
        return True

    return None


def extract_page_three(
    page: DocumentPage,
) -> PageThreeData:
    """
    Extract and validate Page 3 mortgage information.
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

    # ---------------------------------------------------------------
    # Real estate
    # ---------------------------------------------------------------

    real_estate_information = (
        extract_real_estate_information(
            index
        )
    )

    # ---------------------------------------------------------------
    # Loan amount and purpose
    # ---------------------------------------------------------------

    raw_loan_amount = (
        extract_numeric_value_on_right(
            index=index,
            label_text="Loan Amount",
        )
    )

    # ---------------------------------------------------------------
    # Property address
    # ---------------------------------------------------------------

    property_street = None

    property_address_label = (
        index.find_containing_text(
            "Property Address Street"
        )
    )

    if property_address_label is not None:
        property_street_element = (
            index.nearest_right(
                anchor=property_address_label,
                maximum_horizontal_gap=600,
                vertical_tolerance=35,
            )
        )

        if property_street_element is not None:
            property_street = clean_text(
                property_street_element.text
            )

    property_city = None

    city_elements = [
        element
        for element in index.elements
        if normalize_option_text(
            element.text
        ) == "city"
    ]

    if city_elements:
        property_city_element = (
            index.nearest_right(
                anchor=city_elements[0],
                maximum_horizontal_gap=300,
                vertical_tolerance=35,
            )
        )

        if property_city_element is not None:
            property_city = clean_text(
                property_city_element.text
            )

            if property_city is not None:
                property_city = (
                    property_city.title()
                )

    state_value, _ = find_combined_value(
        index=index,
        prefixes=["State"],
    )

    zip_value, _ = find_combined_value(
        index=index,
        prefixes=["ZIP"],
    )

    county_value, _ = find_combined_value(
        index=index,
        prefixes=["County"],
    )

    number_of_units_element = (
        index.find_containing_text(
            "Number of Units"
        )
    )

    raw_property_value = (
        extract_numeric_value_on_right(
            index=index,
            label_text="Property Value",
            maximum_horizontal_gap=500,
            vertical_tolerance=40,
        )
    )

    loan_information = LoanInformation(
        loan_amount=normalize_currency(
            raw_loan_amount
        ),
        loan_purpose=extract_loan_purpose(
            index
        ),
        property_street=property_street,
        property_city=clean_text(
            property_city
        ),
        property_state=clean_text(
            state_value
        ),
        property_zip=clean_text(
            zip_value
        ),
        property_county=clean_text(
            county_value
        ),
        occupancy_type=extract_occupancy_type(
            index
        ),
        number_of_units=normalize_integer(
            (
                number_of_units_element.text
                if number_of_units_element
                else None
            )
        ),
        property_value=normalize_currency(
            raw_property_value
        ),
    )

    # ---------------------------------------------------------------
    # Property details
    # ---------------------------------------------------------------

    property_details = extract_property_details(
        index
    )

    # ---------------------------------------------------------------
    # Gift/grant information
    # ---------------------------------------------------------------

    gift_type_element = (
        index.find_containing_text(
            "Gift of Equity"
        )
    )

    gift_source_element = (
        index.find_containing_text(
            "Parent"
        )
    )

    raw_gift_value = (
        extract_numeric_value_on_right(
            index=index,
            label_text="Cash or Market Value",
            maximum_horizontal_gap=500,
            vertical_tolerance=80,
        )
    )

    # Header-based lookup could select the value on the row below.
    # If it fails, search for a currency value aligned with Parent.
    if (
        normalize_currency(
            raw_gift_value
        )
        is None
        and gift_source_element is not None
    ):
        gift_source_center_y = (
            gift_source_element.bounding_box.y1
            + gift_source_element.bounding_box.y2
        ) / 2

        gift_value_candidates = [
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
                    - gift_source_center_y
                )
                <= 30
                and normalize_currency(
                    element.text
                )
                is not None
            )
        ]

        gift_value_candidates.sort(
            key=lambda element: (
                element.bounding_box.x1
            )
        )

        if gift_value_candidates:
            raw_gift_value = (
                gift_value_candidates[-1].text
            )

    gift_information = GiftGrantInformation(
        gift_type=(
            "Gift of Equity"
            if gift_type_element is not None
            else None
        ),
        deposited=extract_deposited_status(
            index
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
        loan_information=loan_information,
        property_details=property_details,
        gift_information=gift_information,
    )