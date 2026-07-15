from datetime import date
from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class EmploymentInformation(BaseModel):
    """Current employment information extracted from Page 1."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    employer_name: str | None = None
    employer_street: str | None = None
    employer_city: str | None = None
    employer_state: str | None = None
    employer_zip: str | None = None

    position_title: str | None = None
    employment_start_date: date | None = None

    years_in_profession: int | None = Field(
        default=None,
        ge=0,
    )

    months_in_profession: int | None = Field(
        default=None,
        ge=0,
        le=11,
    )


class IncomeInformation(BaseModel):
    """Gross monthly income extracted from Page 1."""

    model_config = ConfigDict(
        extra="forbid",
    )

    base_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    overtime_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    bonus_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    commission_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    military_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    other_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    total_monthly_income: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )