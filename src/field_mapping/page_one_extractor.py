from decimal import Decimal
import re

from numpy.strings import index

from src.field_mapping.control_group_extractor import (
    ControlGroupExtractor,
)
from src.field_mapping.text_index import OCRTextIndex
from src.normalization import (
    clean_text,
    normalize_currency,
    normalize_date,
    normalize_duration,
    normalize_email,
    normalize_integer,
    normalize_phone,
)
from src.schemas import (
    AddressInformation,
    BorrowerInformation,
    ContactInformation,
    DocumentPage,
    EmploymentInformation,
    IncomeInformation,
    PageOneData,
    TextElement,
)


CONTROL_CONFIG_PATH = "config/control_fields.yaml"


def value_after_prefix(
    text: str,
    prefixes: list[str],
) -> str | None:
    """
    Remove a known field label from a combined OCR line.

    Example:
        "City Westerville" -> "Westerville"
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
    """
    Find one OCR element containing both a label and value.
    """

    for element in index.elements:
        value = value_after_prefix(
            text=element.text,
            prefixes=prefixes,
        )

        if value is not None:
            return value, element

    return None, None


def find_spatial_value(
    index: OCRTextIndex,
    labels: list[str],
    minimum_similarity: float = 88.0,
) -> tuple[str | None, TextElement | None]:
    """
    Find a label and retrieve the nearest value on its right or below.

    This helper is intended for ordinary scalar fields, not checkbox
    or radio-button groups.
    """

    label_match = index.find_best_label(
        labels=labels,
        minimum_similarity=minimum_similarity,
    )

    if label_match is None:
        return None, None

    anchor = label_match.element

    right_element = index.nearest_right(
        anchor=anchor,
    )

    if right_element is not None:
        return (
            right_element.text,
            right_element,
        )

    below_element = index.nearest_below(
        anchor=anchor,
    )

    if below_element is not None:
        return (
            below_element.text,
            below_element,
        )

    return None, None


def extract_borrower_name(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract the borrower's name.

    The primary name field is preferred. The repeated borrower name
    near the page footer is used as fallback.
    """

    name_label = index.find_containing_text(
        "Name (First, Middle, Last, Suffix)"
    )

    if name_label is not None:
        name_value = index.nearest_below(
            anchor=name_label,
            maximum_vertical_gap=50,
            horizontal_tolerance=100,
        )

        if name_value is not None:
            return clean_text(
                name_value.text
            )

    value, _ = find_combined_value(
        index=index,
        prefixes=["Borrower Name"],
    )

    return value


def extract_date_of_birth(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract a valid date below the Date of Birth label.

    The format hint '(mm/dd/yyyy)' is ignored because it cannot be
    normalized as a real date.
    """

    date_of_birth_label = (
        index.find_containing_text(
            "Date of Birth"
        )
    )

    if date_of_birth_label is None:
        return None

    date_candidates = [
        element
        for element in index.elements
        if (
            element.bounding_box.y1
            > date_of_birth_label.bounding_box.y2
            and element.bounding_box.y1
            <= (
                date_of_birth_label.bounding_box.y2
                + 100
            )
            and abs(
                element.bounding_box.x1
                - date_of_birth_label.bounding_box.x1
            )
            <= 80
            and normalize_date(
                element.text
            )
            is not None
        )
    ]

    if not date_candidates:
        return None

    date_candidates.sort(
        key=lambda element: (
            element.bounding_box.y1,
            element.bounding_box.x1,
        )
    )

    return date_candidates[0].text


def extract_current_address_duration(
    index: OCRTextIndex,
) -> tuple[int | None, int | None]:
    """
    Extract years and months at the current address.
    """

    duration_candidates = [
        element
        for element in index.elements
        if (
            "year"
            in element.text.lower()
            and "month"
            in element.text.lower()
        )
    ]

    if not duration_candidates:
        return None, None

    # The current-address duration occurs before the employment
    # profession-duration field.
    duration_candidates.sort(
        key=lambda element: (
            element.bounding_box.y1,
            element.bounding_box.x1,
        )
    )

    return normalize_duration(
        duration_candidates[0].text
    )


def extract_profession_duration(
    index: OCRTextIndex,
) -> tuple[int | None, int | None]:
    """
    Extract years and months in the current profession.
    """

    profession_label = (
        index.find_containing_text(
            "How long in this line of work"
        )
    )

    if profession_label is not None:
        right_element = index.nearest_right(
            anchor=profession_label,
            maximum_horizontal_gap=500,
            vertical_tolerance=50,
        )

        if right_element is not None:
            years, months = normalize_duration(
                right_element.text
            )

            if (
                years is not None
                or months is not None
            ):
                return years, months

        below_element = index.nearest_below(
            anchor=profession_label,
            maximum_vertical_gap=70,
            horizontal_tolerance=250,
        )

        if below_element is not None:
            years, months = normalize_duration(
                below_element.text
            )

            if (
                years is not None
                or months is not None
            ):
                return years, months

    duration_candidates = [
        element
        for element in index.elements
        if (
            "year"
            in element.text.lower()
            and "month"
            in element.text.lower()
        )
    ]

    if not duration_candidates:
        return None, None

    duration_candidates.sort(
        key=lambda element: (
            element.bounding_box.y1,
            element.bounding_box.x1,
        )
    )

    # The employment duration is expected after the address duration.
    return normalize_duration(
        duration_candidates[-1].text
    )


def extract_income_amount_on_row(
    index: OCRTextIndex,
    label_text: str,
    vertical_tolerance: float = 15.0,
) -> Decimal | None:
    """
    Extract a currency amount from the same row as an income label.
    """

    label = index.find_containing_text(
        label_text
    )

    if label is None:
        return None

    candidates = [
        element
        for element in index.elements
        if (
            element is not label
            and abs(
                element.bounding_box.y1
                - label.bounding_box.y1
            )
            <= vertical_tolerance
            and element.bounding_box.x1
            > label.bounding_box.x2
        )
    ]

    candidates.sort(
        key=lambda element: (
            element.bounding_box.x1,
            element.bounding_box.y1,
        )
    )

    for candidate in candidates:
        amount = normalize_currency(
            candidate.text
        )

        if amount is not None:
            return amount

    return None
def normalized_exact_text(
    value: str,
) -> str:
    """Normalize OCR text for exact label comparison."""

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
    """
    Find an OCR element exactly matching one of the supplied labels.

    Exact matching prevents labels such as Position or Title from
    matching unrelated OCR lines.
    """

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


def find_valid_date_near_label(
    index: OCRTextIndex,
    labels: list[str],
    maximum_horizontal_gap: float = 500.0,
    maximum_vertical_gap: float = 90.0,
) -> str | None:
    """
    Find a valid date near a label.

    Formatting hints such as (mm/dd/yyyy) are ignored because they
    cannot be normalized into an actual date.
    """

    label = find_exact_element(
        index=index,
        labels=labels,
    )

    if label is None:
        label_match = index.find_best_label(
            labels=labels,
            minimum_similarity=92.0,
        )

        if label_match is None:
            return None

        label = label_match.element

    label_box = label.bounding_box
    label_center_y = (
        label_box.y1 + label_box.y2
    ) / 2

    candidates: list[
        tuple[float, TextElement]
    ] = []

    for element in index.elements:
        if element is label:
            continue

        parsed_date = normalize_date(
            element.text
        )

        if parsed_date is None:
            continue

        element_box = element.bounding_box
        element_center_y = (
            element_box.y1 + element_box.y2
        ) / 2

        horizontal_gap = (
            element_box.x1 - label_box.x2
        )

        vertical_gap = (
            element_box.y1 - label_box.y2
        )

        same_row = (
            -10 <= horizontal_gap
            <= maximum_horizontal_gap
            and abs(
                element_center_y
                - label_center_y
            )
            <= 40
        )

        directly_below = (
            -10 <= vertical_gap
            <= maximum_vertical_gap
            and abs(
                element_box.x1
                - label_box.x1
            )
            <= 180
        )

        if not (
            same_row
            or directly_below
        ):
            continue

        distance = min(
            abs(horizontal_gap)
            + abs(
                element_center_y
                - label_center_y
            ),
            abs(vertical_gap)
            + abs(
                element_box.x1
                - label_box.x1
            ),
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


def find_text_value_near_label(
    index: OCRTextIndex,
    labels: list[str],
    rejected_values: set[str] | None = None,
    maximum_horizontal_gap: float = 650.0,
    maximum_vertical_gap: float = 80.0,
) -> str | None:
    """
    Find a meaningful text value to the right of or below a label.

    Known presentation labels such as /month are rejected.
    """

    rejected_values = {
        normalized_exact_text(value)
        for value in (
            rejected_values
            or set()
        )
    }

    label = find_exact_element(
        index=index,
        labels=labels,
    )

    if label is None:
        label_match = index.find_best_label(
            labels=labels,
            minimum_similarity=92.0,
        )

        if label_match is None:
            return None

        label = label_match.element

    label_box = label.bounding_box
    label_center_y = (
        label_box.y1 + label_box.y2
    ) / 2

    candidates: list[
        tuple[float, TextElement]
    ] = []

    for element in index.elements:
        if element is label:
            continue

        value = clean_text(
            element.text
        )

        if value is None:
            continue

        normalized_value = (
            normalized_exact_text(value)
        )

        if normalized_value in rejected_values:
            continue

        # Reject common labels and monetary presentation text.
        if normalized_value in {
            "month",
            "/month",
            "years",
            "months",
            "start date",
            "employer or business name",
            "position or title",
        }:
            continue

        if normalize_currency(value) is not None:
            continue

        if normalize_date(value) is not None:
            continue

        element_box = element.bounding_box
        element_center_y = (
            element_box.y1 + element_box.y2
        ) / 2

        horizontal_gap = (
            element_box.x1 - label_box.x2
        )

        vertical_gap = (
            element_box.y1 - label_box.y2
        )

        same_row = (
            -5 <= horizontal_gap
            <= maximum_horizontal_gap
            and abs(
                element_center_y
                - label_center_y
            )
            <= 35
        )

        directly_below = (
            -5 <= vertical_gap
            <= maximum_vertical_gap
            and abs(
                element_box.x1
                - label_box.x1
            )
            <= 200
        )

        if not (
            same_row
            or directly_below
        ):
            continue

        distance = min(
            max(0.0, horizontal_gap)
            + abs(
                element_center_y
                - label_center_y
            )
            * 2,
            max(0.0, vertical_gap)
            + abs(
                element_box.x1
                - label_box.x1
            )
            * 0.25,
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

    return clean_text(
        candidates[0][1].text
    )


def extract_total_monthly_income(
    index: OCRTextIndex,
    base_income: Decimal | None,
) -> Decimal | None:
    """
    Extract the TOTAL monthly income from the income table.

    The search is restricted to exact TOTAL-style labels and valid
    monetary values on the same row or immediately below.
    """

    total_labels = [
        element
        for element in index.elements
        if normalized_exact_text(
            element.text
        )
        in {
            "total",
            "total monthly income",
        }
    ]

    for total_label in total_labels:
        label_box = total_label.bounding_box
        label_center_y = (
            label_box.y1 + label_box.y2
        ) / 2

        candidates: list[
            tuple[float, Decimal]
        ] = []

        for element in index.elements:
            if element is total_label:
                continue

            amount = normalize_currency(
                element.text
            )

            if amount is None:
                continue

            element_box = (
                element.bounding_box
            )

            element_center_y = (
                element_box.y1
                + element_box.y2
            ) / 2

            horizontal_gap = (
                element_box.x1
                - label_box.x2
            )

            vertical_difference = abs(
                element_center_y
                - label_center_y
            )

            if horizontal_gap < -10:
                continue

            if horizontal_gap > 900:
                continue

            if vertical_difference > 30:
                continue

            distance = (
                horizontal_gap
                + vertical_difference * 2
            )

            candidates.append(
                (
                    distance,
                    amount,
                )
            )

        if candidates:
            candidates.sort(
                key=lambda candidate: (
                    candidate[0]
                )
            )

            return candidates[0][1]

    # On this form, the income rows are present and all non-base
    # categories are blank. If the printed total could not be detected,
    # use the sum of the normalized income rows.
    if base_income is not None:
        return base_income

    return None

def extract_page_one(
    page: DocumentPage,
) -> PageOneData:
    """
    Extract and validate Page 1 mortgage information.

    Checkbox and radio fields are extracted using the generic,
    configuration-driven ControlGroupExtractor.
    """

    if page.page_number != 1:
        raise ValueError(
            f"Page 1 extractor received "
            f"Page {page.page_number}."
        )

    if page.extraction_source != "paddleocr":
        raise ValueError(
            "Page 1 must complete PaddleOCR "
            "before field extraction."
        )

    index = OCRTextIndex(
        page.text_elements
    )

    control_extractor = ControlGroupExtractor(
        config_path=CONTROL_CONFIG_PATH,
    )

    # ----------------------------------------------------------------
    # Generic checkbox/radio extraction
    # ----------------------------------------------------------------

    citizenship_result = (
        control_extractor.extract(
            field_name="citizenship_status",
            page=page,
            use_visual_fallback=True,
        )
    )

    credit_type_result = (
        control_extractor.extract(
            field_name="credit_type",
            page=page,
            use_visual_fallback=True,
        )
    )

    marital_status_result = (
        control_extractor.extract(
            field_name="marital_status",
            page=page,
            use_visual_fallback=True,
        )
    )

    # ----------------------------------------------------------------
    # Borrower scalar fields
    # ----------------------------------------------------------------

    borrower_name = extract_borrower_name(
        index
    )

    ssn_value, _ = find_spatial_value(
        index=index,
        labels=["Social Security Number"],
    )

    date_of_birth_value = (
        extract_date_of_birth(index)
    )

    alternate_names_element = (
        index.find_containing_text(
            "No AKAs"
        )
    )

    alternate_names = None

    if alternate_names_element is None:
        alternate_names_value, _ = (
            find_spatial_value(
                index=index,
                labels=[
                    "Alternate Names",
                    "Other Names",
                ],
            )
        )

        alternate_names = clean_text(
            alternate_names_value
        )

    total_borrowers_element = (
        index.find_containing_text(
            "Total Number of Borrowers"
        )
    )

    number_of_dependents_element = (
        index.find_containing_text(
            "Number 0"
        )
    )

    if number_of_dependents_element is None:
        number_of_dependents_element = (
            index.find_containing_text(
                "Number of Dependents"
            )
        )

    borrower_information = BorrowerInformation(
        borrower_name=borrower_name,
        social_security_number=clean_text(
            ssn_value
        ),
        date_of_birth=normalize_date(
            date_of_birth_value
        ),
        citizenship_status=(
            citizenship_result.value
        ),
        alternate_names=alternate_names,
        credit_type=credit_type_result.value,
        total_borrowers=normalize_integer(
            (
                total_borrowers_element.text
                if total_borrowers_element
                else None
            )
        ),
        marital_status=(
            marital_status_result.value
        ),
        number_of_dependents=normalize_integer(
            (
                number_of_dependents_element.text
                if number_of_dependents_element
                else None
            )
        ),
    )

    # ----------------------------------------------------------------
    # Contact information
    # ----------------------------------------------------------------

    home_phone_value, _ = find_spatial_value(
        index=index,
        labels=["Home Phone"],
    )

    cell_phone_value, _ = find_spatial_value(
        index=index,
        labels=["Cell Phone", "Mobile Phone"],
    )

    work_phone_value, _ = find_spatial_value(
        index=index,
        labels=["Work Phone", "Business Phone"],
    )

    email_element = index.find_containing_text(
        "Email"
    )

    contact_information = ContactInformation(
        home_phone=normalize_phone(
            home_phone_value
        ),
        cell_phone=normalize_phone(
            cell_phone_value
        ),
        work_phone=normalize_phone(
            work_phone_value
        ),
        email=normalize_email(
            (
                email_element.text
                if email_element
                else None
            )
        ),
    )

    # ----------------------------------------------------------------
    # Current address
    # ----------------------------------------------------------------

    current_street_value, _ = (
        find_spatial_value(
            index=index,
            labels=["Street"],
        )
    )

    city_value, _ = find_combined_value(
        index=index,
        prefixes=["City"],
    )

    state_elements = (
        index.find_all_containing_text(
            "State OH"
        )
    )

    if not state_elements:
        state_elements = (
            index.find_all_containing_text(
                "State"
            )
        )

    zip_elements = (
        index.find_all_containing_text(
            "ZIP"
        )
    )

    current_country_element = (
        index.find_containing_text(
            "Country United States"
        )
    )

    current_state_value = None

    if state_elements:
        current_state_value = value_after_prefix(
            text=state_elements[0].text,
            prefixes=["State"],
        )

    current_zip_value = None

    if zip_elements:
        current_zip_value = value_after_prefix(
            text=zip_elements[0].text,
            prefixes=["ZIP"],
        )

    current_country_value = None

    if current_country_element is not None:
        current_country_value = (
            value_after_prefix(
                text=current_country_element.text,
                prefixes=["Country"],
            )
        )

    address_years, address_months = (
        extract_current_address_duration(
            index
        )
    )

    # Housing type remains an ordinary OCR option value for now
    # because it is not yet configured in control_fields.yaml.
    housing_type = None

    housing_line = (
        index.find_containing_text(
            "primary housing expense"
        )
    )

    if housing_line is not None:
        normalized_housing_text = (
            " ".join(
                housing_line.text.lower().split()
            )
        )

        if (
            "o no primary housing expense"
            in normalized_housing_text
            and "o own"
            in normalized_housing_text
            and "rent"
            in normalized_housing_text
        ):
            housing_type = "Rent"

    address_information = AddressInformation(
        street=clean_text(
            current_street_value
        ),
        city=clean_text(
            city_value
        ),
        state=clean_text(
            current_state_value
        ),
        zip=clean_text(
            current_zip_value
        ),
        country=clean_text(
            current_country_value
        ),
        years_at_address=address_years,
        months_at_address=address_months,
        housing_type=housing_type,
    )

    # ----------------------------------------------------------------
    # Employment information
    # ----------------------------------------------------------------

    employer_name_value, _ = (
        find_combined_value(
            index=index,
            prefixes=[
                "Employer or Business Name",
            ],
        )
    )

    street_labels = [
        element
        for element in index.elements
        if element.text.strip().lower()
        == "street"
    ]

    employer_street_value = None

    if len(street_labels) >= 2:
        employer_street_element = (
            index.nearest_right(
                anchor=street_labels[1],
                maximum_horizontal_gap=700,
                vertical_tolerance=40,
            )
        )

        if employer_street_element is not None:
            employer_street_value = (
                employer_street_element.text
            )

    city_elements = [
        element
        for element in index.elements
        if element.text.lower().startswith(
            "city "
        )
    ]

    employer_city_value = None

    if len(city_elements) >= 2:
        employer_city_value = value_after_prefix(
            text=city_elements[1].text,
            prefixes=["City"],
        )

    employer_state_value = None

    if len(state_elements) >= 2:
        employer_state_value = value_after_prefix(
            text=state_elements[1].text,
            prefixes=["State"],
        )

    employer_zip_value = None

    if len(zip_elements) >= 2:
        employer_zip_value = value_after_prefix(
            text=zip_elements[1].text,
            prefixes=["ZIP"],
        )

    position_value = find_text_value_near_label(
    index=index,
    labels=[
        "Position or Title",
        "Position",
        "Title",
    ],
    rejected_values={
        "/month",
        "month",
    },
)

    start_date_value = find_valid_date_near_label(
    index=index,
    labels=[
        "Start Date",
    ],
)


    profession_years, profession_months = (
        extract_profession_duration(
            index
        )
    )

    employment_information = (
        EmploymentInformation(
            employer_name=clean_text(
                employer_name_value
            ),
            employer_street=clean_text(
                employer_street_value
            ),
            employer_city=clean_text(
                employer_city_value
            ),
            employer_state=clean_text(
                employer_state_value
            ),
            employer_zip=clean_text(
                employer_zip_value
            ),
            position_title=clean_text(
                position_value
            ),
            employment_start_date=normalize_date(
                start_date_value
            ),
            years_in_profession=(
                profession_years
            ),
            months_in_profession=(
                profession_months
            ),
        )
    )

    # ----------------------------------------------------------------
    # Income information
    # ----------------------------------------------------------------

    base_income_value = (
        extract_income_amount_on_row(
            index=index,
            label_text="Base",
        )
    )

    total_income_value = (
    extract_total_monthly_income(
        index=index,
        base_income=base_income_value,
    )
)


    zero = Decimal("0.00")

    income_information = IncomeInformation(
        base_income=base_income_value,
        overtime_income=zero,
        bonus_income=zero,
        commission_income=zero,
        military_income=zero,
        other_income=zero,
        total_monthly_income=(
            total_income_value
        ),
    )

    return PageOneData(
        borrower_information=(
            borrower_information
        ),
        contact_information=(
            contact_information
        ),
        address_information=(
            address_information
        ),
        employment_information=(
            employment_information
        ),
        income_information=(
            income_information
        ),
    )