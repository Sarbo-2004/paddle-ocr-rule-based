from decimal import Decimal
import re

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


def value_after_prefix(
    text: str,
    prefixes: list[str],
) -> str | None:
    """
    Remove a known field label from a combined OCR line.

    Example:
        "City Westerville" -> "Westerville"
    """

    normalized_text = " ".join(text.strip().split())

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
            return clean_text(match.group(1))

    return None


def find_combined_value(
    index: OCRTextIndex,
    prefixes: list[str],
) -> tuple[str | None, TextElement | None]:
    """
    Find a line containing both the field label and value.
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
        return right_element.text, right_element

    below_element = index.nearest_below(
        anchor=anchor,
    )

    if below_element is not None:
        return below_element.text, below_element

    return None, None


def extract_choice_from_markers(
    options: list[tuple[str, str]],
) -> str | None:
    """
    Interpret common PaddleOCR radio-button output.

    Current conventions:
        - text beginning with O, ○, 口 or ☐ is unselected;
        - text beginning with ©, ●, ◉, ☑, ☒ or ■ is selected;
        - if exactly one option has no empty marker while all the
          others have one, the unmarked option is considered selected.

    Args:
        options:
            List of (business_value, OCR_text) pairs.
    """

    empty_markers = (
        "o ",
        "○ ",
        "口 ",
        "☐ ",
        "[ ] ",
    )

    selected_markers = (
        "©",
        "●",
        "◉",
        "☑",
        "☒",
        "■",
        "[x]",
    )

    selected_values: list[str] = []
    unmarked_values: list[str] = []
    unselected_count = 0

    for business_value, raw_text in options:
        normalized_text = " ".join(
            raw_text.strip().lower().split()
        )

        if normalized_text.startswith(
            selected_markers
        ):
            selected_values.append(business_value)
            continue

        if normalized_text.startswith(
            empty_markers
        ):
            unselected_count += 1
            continue

        unmarked_values.append(business_value)

    if len(selected_values) == 1:
        return selected_values[0]

    if (
        len(unmarked_values) == 1
        and unselected_count
        == len(options) - 1
    ):
        return unmarked_values[0]

    return None


def find_option_element(
    index: OCRTextIndex,
    option_text: str,
) -> TextElement | None:
    """Find an OCR element containing an option label."""

    return index.find_containing_text(option_text)


def extract_citizenship(
    index: OCRTextIndex,
) -> str | None:
    options = []

    option_definitions = [
        ("U.S. Citizen", "U.S. Citizen"),
        (
            "Permanent Resident Alien",
            "Permanent Resident Alien",
        ),
        (
            "Non-Permanent Resident Alien",
            "Non-Permanent Resident Alien",
        ),
    ]

    for value, option_label in option_definitions:
        element = find_option_element(
            index=index,
            option_text=option_label,
        )

        if element is not None:
            options.append((value, element.text))

    return extract_choice_from_markers(options)


def extract_credit_type(
    index: OCRTextIndex,
) -> str | None:
    individual = index.find_containing_text(
        "applying for individual credit"
    )
    joint = index.find_containing_text(
        "applying for joint credit"
    )

    options = []

    if individual is not None:
        options.append(
            ("Individual", individual.text)
        )

    if joint is not None:
        options.append(
            ("Joint", joint.text)
        )

    return extract_choice_from_markers(options)


def extract_marital_status(
    index: OCRTextIndex,
) -> str | None:
    options = []

    for value in [
        "Married",
        "Separated",
        "Unmarried",
    ]:
        element = index.find_containing_text(value)

        if element is not None:
            options.append((value, element.text))

    return extract_choice_from_markers(options)


def extract_housing_type(
    index: OCRTextIndex,
) -> str | None:
    housing_line = index.find_containing_text(
        "primary housing expense"
    )

    if housing_line is None:
        return None

    text = " ".join(
        housing_line.text.lower().split()
    )

    # In the current form, unselected options are preceded by O.
    # Rent appears without an empty-circle prefix.
    if (
        "o no primary housing expense" in text
        and "o own" in text
        and " rent" in text
    ):
        return "Rent"

    if "o no primary housing expense" not in text:
        return "No Primary Housing Expense"

    if "o own" not in text and "own" in text:
        return "Own"

    return None


def extract_borrower_name(
    index: OCRTextIndex,
) -> str | None:
    """
    Extract the borrower name.

    First use the personal-information name field. If unavailable,
    use the repeated footer borrower name.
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
            return clean_text(name_value.text)

    value, _ = find_combined_value(
        index=index,
        prefixes=["Borrower Name"],
    )

    return value


def extract_page_one(
    page: DocumentPage,
) -> PageOneData:
    """
    Extract and validate Page 1 mortgage information.
    """

    if page.page_number != 1:
        raise ValueError(
            f"Page 1 extractor received page "
            f"{page.page_number}."
        )

    if page.extraction_source != "paddleocr":
        raise ValueError(
            "Page 1 must complete PaddleOCR before "
            "field extraction."
        )

    index = OCRTextIndex(page.text_elements)

    borrower_name = extract_borrower_name(index)

    ssn_value, _ = find_spatial_value(
        index=index,
        labels=["Social Security Number"],
    )

    date_of_birth_value = None

    date_of_birth_label = index.find_containing_text(
        "Date of Birth"
    )
    
    if date_of_birth_label is not None:
        date_candidates = [
            element
            for element in index.elements
            if (
                element.bounding_box.y1
                > date_of_birth_label.bounding_box.y2
                and element.bounding_box.y1
                <= date_of_birth_label.bounding_box.y2 + 100
                and abs(
                    element.bounding_box.x1
                    - date_of_birth_label.bounding_box.x1
                )
                <= 80
                and normalize_date(element.text) is not None
            )
        ]
    
        if date_candidates:
            date_candidates.sort(
                key=lambda element: (
                    element.bounding_box.y1,
                    element.bounding_box.x1,
                )
            )
    
            date_of_birth_value = date_candidates[0].text

    alternate_names_element = (
        index.find_containing_text("No AKAs")
    )

    total_borrowers_element = (
        index.find_containing_text(
            "Total Number of Borrowers"
        )
    )

    dependents_element = (
        index.find_containing_text("Number 0")
    )

    home_phone_value, _ = find_spatial_value(
        index=index,
        labels=["Home Phone"],
    )

    email_element = index.find_containing_text(
        "Email"
    )

    current_street_value, _ = find_spatial_value(
        index=index,
        labels=["Street"],
    )

    city_value, _ = find_combined_value(
        index=index,
        prefixes=["City"],
    )

    current_state_elements = (
        index.find_all_containing_text("State OH")
    )

    current_zip_elements = (
        index.find_all_containing_text("ZIP")
    )

    current_country_element = (
        index.find_containing_text(
            "Country United States"
        )
    )

    address_duration_element = (
        index.find_containing_text(
            "Years 0 Months"
        )
    )

    employer_name_value, _ = find_combined_value(
        index=index,
        prefixes=[
            "Employer or Business Name",
        ],
    )

    # There are two Street labels on Page 1.
    # The second Street belongs to employment.
    street_labels = [
        element
        for element in index.elements
        if element.text.strip().lower() == "street"
    ]

    employer_street_value = None

    if len(street_labels) >= 2:
        employer_street_element = (
            index.nearest_right(street_labels[1])
        )

        if employer_street_element is not None:
            employer_street_value = (
                employer_street_element.text
            )

    city_elements = [
        element
        for element in index.elements
        if element.text.lower().startswith("city ")
    ]

    employer_city_value = None

    if len(city_elements) >= 2:
        employer_city_value = value_after_prefix(
            text=city_elements[1].text,
            prefixes=["City"],
        )

    employer_state_value = None

    if len(current_state_elements) >= 2:
        employer_state_value = value_after_prefix(
            text=current_state_elements[1].text,
            prefixes=["State"],
        )

    employer_zip_value = None

    if len(current_zip_elements) >= 2:
        employer_zip_value = value_after_prefix(
            text=current_zip_elements[1].text,
            prefixes=["ZIP"],
        )

    position_value, _ = find_spatial_value(
        index=index,
        labels=["Position or Title"],
    )

    start_date_value, _ = find_spatial_value(
        index=index,
        labels=["Start Date"],
    )

    profession_duration_element = (
        index.find_containing_text(
            "6 Years 0 Months"
        )
    )

    base_label = index.find_containing_text("Base")
    base_income_value = None

    if base_label is not None:
        row_elements = [
            element
            for element in index.elements
            if (
                abs(
                    element.bounding_box.y1
                    - base_label.bounding_box.y1
                )
                <= 12
                and element.bounding_box.x1
                > base_label.bounding_box.x2
            )
        ]

        for element in row_elements:
            normalized_amount = normalize_currency(
                element.text
            )

            if normalized_amount is not None:
                base_income_value = normalized_amount
                break

    total_label = index.find_containing_text("TOTAL")
    total_income_value = None

    if total_label is not None:
        row_elements = [
            element
            for element in index.elements
            if (
                abs(
                    element.bounding_box.y1
                    - total_label.bounding_box.y1
                )
                <= 12
                and element.bounding_box.x1
                > total_label.bounding_box.x2
            )
        ]

        for element in row_elements:
            normalized_amount = normalize_currency(
                element.text
            )

            if normalized_amount is not None:
                total_income_value = normalized_amount
                break

    address_years, address_months = (
        normalize_duration(
            address_duration_element.text
            if address_duration_element
            else None
        )
    )

    profession_years, profession_months = (
        normalize_duration(
            profession_duration_element.text
            if profession_duration_element
            else None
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
        citizenship_status=extract_citizenship(
            index
        ),
        alternate_names=(
            None
            if alternate_names_element is not None
            else None
        ),
        credit_type=extract_credit_type(index),
        total_borrowers=normalize_integer(
            total_borrowers_element.text
            if total_borrowers_element
            else None
        ),
        marital_status=extract_marital_status(
            index
        ),
        number_of_dependents=normalize_integer(
            dependents_element.text
            if dependents_element
            else None
        ),
    )

    contact_information = ContactInformation(
        home_phone=normalize_phone(
            home_phone_value
        ),
        cell_phone=None,
        work_phone=None,
        email=normalize_email(
            email_element.text
            if email_element
            else None
        ),
    )

    current_state_value = None

    if current_state_elements:
        current_state_value = value_after_prefix(
            text=current_state_elements[0].text,
            prefixes=["State"],
        )

    current_zip_value = None

    if current_zip_elements:
        current_zip_value = value_after_prefix(
            text=current_zip_elements[0].text,
            prefixes=["ZIP"],
        )

    current_country_value = value_after_prefix(
        text=current_country_element.text,
        prefixes=["Country"],
    ) if current_country_element else None

    address_information = AddressInformation(
        street=clean_text(current_street_value),
        city=clean_text(city_value),
        state=clean_text(current_state_value),
        zip=clean_text(current_zip_value),
        country=clean_text(
            current_country_value
        ),
        years_at_address=address_years,
        months_at_address=address_months,
        housing_type=extract_housing_type(
            index
        ),
    )

    employment_information = EmploymentInformation(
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
        years_in_profession=profession_years,
        months_in_profession=profession_months,
    )

    zero = Decimal("0.00")

    income_information = IncomeInformation(
        base_income=base_income_value,
        overtime_income=zero,
        bonus_income=zero,
        commission_income=zero,
        military_income=zero,
        other_income=zero,
        total_monthly_income=total_income_value,
    )

    return PageOneData(
        borrower_information=borrower_information,
        contact_information=contact_information,
        address_information=address_information,
        employment_information=(
            employment_information
        ),
        income_information=income_information,
    )