from datetime import date
from decimal import Decimal

import pytest

from src.normalization import (
    clean_text,
    normalize_boolean,
    normalize_currency,
    normalize_date,
    normalize_duration,
    normalize_email,
    normalize_integer,
    normalize_phone,
)


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("$4,750.01", Decimal("4750.01")),
        ("4,750.01 /month", Decimal("4750.01")),
        ("$ 85,500.00", Decimal("85500.00")),
        ("107,000.00", Decimal("107000.00")),
        ("536.73", Decimal("536.73")),
        ("$21,500.00", Decimal("21500.00")),
        ("S 32,680.00", Decimal("32680.00")),
        (None, None),
        ("", None),
    ],
)
def test_normalize_currency(
    raw_value: str | None,
    expected: Decimal | None,
) -> None:
    assert normalize_currency(raw_value) == expected


def test_normalize_blank_currency_as_zero() -> None:
    assert normalize_currency(
        "",
        blank_as_zero=True,
    ) == Decimal("0.00")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("Total Number of Borrowers: 1", 1),
        ("Number 0", 0),
        ("Number of Units 1", 1),
        ("Property Count: 3", 3),
        ("No number available", None),
    ],
)
def test_normalize_integer(
    raw_value: str,
    expected: int | None,
) -> None:
    assert normalize_integer(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("11/16/1971", date(1971, 11, 16)),
        ("04/09/2016", date(2016, 4, 9)),
        ("Date: 04/09/2016", date(2016, 4, 9)),
        ("Does not apply", None),
        ("invalid", None),
    ],
)
def test_normalize_date(
    raw_value: str,
    expected: date | None,
) -> None:
    assert normalize_date(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("7 Years 0 Months", (7, 0)),
        ("6 Years 0 Months", (6, 0)),
        ("3 Months", (None, 3)),
        ("2 Years", (2, None)),
        ("Does not apply", (None, None)),
    ],
)
def test_normalize_duration(
    raw_value: str,
    expected: tuple[int | None, int | None],
) -> None:
    assert normalize_duration(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("(614) 946-7438", "(614) 946-7438"),
        ("614-946-7438", "(614) 946-7438"),
        ("1-614-946-7438", "(614) 946-7438"),
        ("", None),
    ],
)
def test_normalize_phone(
    raw_value: str,
    expected: str | None,
) -> None:
    assert normalize_phone(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (
            "Email kelly.borne@terracon.com",
            "kelly.borne@terracon.com",
        ),
        (
            "TEST.USER@EXAMPLE.COM",
            "test.user@example.com",
        ),
        ("No email", None),
    ],
)
def test_normalize_email(
    raw_value: str,
    expected: str | None,
) -> None:
    assert normalize_email(raw_value) == expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("yes", True),
        ("NO", False),
        ("checked", True),
        ("unchecked", False),
        ("unknown", None),
    ],
)
def test_normalize_boolean(
    raw_value: str,
    expected: bool | None,
) -> None:
    assert normalize_boolean(raw_value) is expected


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("  Kelly   Borne  ", "Kelly Borne"),
        ("Does not apply", None),
        ("N/A", None),
        ("", None),
        (None, None),
    ],
)
def test_clean_text(
    raw_value: str | None,
    expected: str | None,
) -> None:
    assert clean_text(raw_value) == expected