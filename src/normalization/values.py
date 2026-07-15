from datetime import date
from decimal import Decimal, InvalidOperation
import re
from typing import Any

from dateutil import parser as date_parser


NULL_TEXT_VALUES = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "not applicable",
    "does not apply",
}


def clean_text(value: Any) -> str | None:
    """
    Normalize a general OCR text value.

    Returns None for empty or non-applicable values.
    """

    if value is None:
        return None

    cleaned_value = " ".join(str(value).strip().split())

    if cleaned_value.lower() in NULL_TEXT_VALUES:
        return None

    return cleaned_value


def normalize_currency(
    value: Any,
    blank_as_zero: bool = False,
) -> Decimal | None:
    """
    Convert OCR currency text into Decimal.

    Examples:
        "$4,750.01"       -> Decimal("4750.01")
        "4,750.01 /month" -> Decimal("4750.01")
        "$ 85,500.00"     -> Decimal("85500.00")
        ""                -> None or Decimal("0.00")
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return Decimal("0.00") if blank_as_zero else None

    # Sometimes PaddleOCR recognizes the dollar sign as S.
    cleaned_value = cleaned_value.replace("−", "-")

    match = re.search(
        pattern=r"-?\d[\d,]*(?:\.\d{1,2})?",
        string=cleaned_value,
    )

    if match is None:
        return Decimal("0.00") if blank_as_zero else None

    numeric_text = match.group(0).replace(",", "")

    try:
        return Decimal(numeric_text).quantize(
            Decimal("0.01")
        )
    except InvalidOperation:
        return Decimal("0.00") if blank_as_zero else None


def normalize_integer(value: Any) -> int | None:
    """
    Extract an integer from OCR text.

    Examples:
        "Total Number of Borrowers: 1" -> 1
        "Number 0"                     -> 0
        "Number of Units 1"            -> 1
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None

    matches = re.findall(
        pattern=r"\d+",
        string=cleaned_value,
    )

    if not matches:
        return None

    # The expected value usually appears at the end of the OCR line.
    return int(matches[-1])


def normalize_date(
    value: Any,
) -> date | None:
    """
    Convert OCR date text into a Python date.

    The mortgage form uses MM/DD/YYYY.
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None

    match = re.search(
        pattern=r"\b\d{1,2}/\d{1,2}/\d{4}\b",
        string=cleaned_value,
    )

    if match is None:
        return None

    try:
        parsed_date = date_parser.parse(
            match.group(0),
            dayfirst=False,
            yearfirst=False,
        )

        return parsed_date.date()

    except (ValueError, OverflowError):
        return None


def normalize_duration(
    value: Any,
) -> tuple[int | None, int | None]:
    """
    Extract years and months from OCR text.

    Examples:
        "7 Years 0 Months" -> (7, 0)
        "6 Years 0 Months" -> (6, 0)
        "3 Months"         -> (None, 3)
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None, None

    years_match = re.search(
        pattern=r"(\d+)\s*years?",
        string=cleaned_value,
        flags=re.IGNORECASE,
    )

    months_match = re.search(
        pattern=r"(\d+)\s*months?",
        string=cleaned_value,
        flags=re.IGNORECASE,
    )

    years = (
        int(years_match.group(1))
        if years_match
        else None
    )

    months = (
        int(months_match.group(1))
        if months_match
        else None
    )

    return years, months


def normalize_phone(value: Any) -> str | None:
    """
    Normalize a US phone number.

    Non-phone OCR labels such as:
        Work Phone
        Ext.
        Cell Phone

    are rejected instead of being returned as field values.
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None

    digits = re.sub(
        pattern=r"\D",
        repl="",
        string=cleaned_value,
    )

    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]

    # Do not return OCR labels or incomplete phone values.
    if len(digits) != 10:
        return None

    return (
        f"({digits[:3]}) "
        f"{digits[3:6]}-"
        f"{digits[6:]}"
    )


def normalize_email(value: Any) -> str | None:
    """
    Extract and normalize an email address from OCR text.

    Example:
        "Email kelly@example.com" -> "kelly@example.com"
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None

    match = re.search(
        pattern=(
            r"[A-Za-z0-9._%+-]+"
            r"@[A-Za-z0-9.-]+"
            r"\.[A-Za-z]{2,}"
        ),
        string=cleaned_value,
    )

    if match is None:
        return None

    return match.group(0).lower()


def normalize_boolean(
    value: Any,
) -> bool | None:
    """
    Normalize explicit textual boolean values.

    This function is not for radio-button detection. It is used only
    after an option such as Yes or No has been selected.
    """

    cleaned_value = clean_text(value)

    if cleaned_value is None:
        return None

    normalized_value = cleaned_value.lower()

    true_values = {
        "yes",
        "true",
        "selected",
        "checked",
        "1",
    }

    false_values = {
        "no",
        "false",
        "not selected",
        "unchecked",
        "0",
    }

    if normalized_value in true_values:
        return True

    if normalized_value in false_values:
        return False

    return None