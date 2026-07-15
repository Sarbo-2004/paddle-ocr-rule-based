from datetime import date
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
)


class BorrowerInformation(BaseModel):
    """Personal information extracted from Page 1."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    borrower_name: str | None = None
    social_security_number: str | None = None
    date_of_birth: date | None = None

    citizenship_status: Literal[
        "U.S. Citizen",
        "Permanent Resident Alien",
        "Non-Permanent Resident Alien",
    ] | None = None

    alternate_names: str | None = None

    credit_type: Literal[
        "Individual",
        "Joint",
    ] | None = None

    total_borrowers: int | None = Field(
        default=None,
        ge=1,
    )

    marital_status: Literal[
        "Married",
        "Separated",
        "Unmarried",
    ] | None = None

    number_of_dependents: int | None = Field(
        default=None,
        ge=0,
    )


class ContactInformation(BaseModel):
    """Borrower contact information extracted from Page 1."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    home_phone: str | None = None
    cell_phone: str | None = None
    work_phone: str | None = None
    email: EmailStr | None = None


class AddressInformation(BaseModel):
    """Borrower's current residential address."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    street: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    country: str | None = None

    years_at_address: int | None = Field(
        default=None,
        ge=0,
    )

    months_at_address: int | None = Field(
        default=None,
        ge=0,
        le=11,
    )

    housing_type: Literal[
        "No Primary Housing Expense",
        "Own",
        "Rent",
    ] | None = None