from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class RealEstateInformation(BaseModel):
    """Real-estate ownership information extracted from Page 3."""

    model_config = ConfigDict(
        extra="forbid",
    )

    owns_real_estate: bool | None = None

    property_count: int | None = Field(
        default=None,
        ge=0,
    )


class LoanInformation(BaseModel):
    """Loan and property information extracted from Page 3."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    loan_amount: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    loan_purpose: Literal[
        "Purchase",
        "Refinance",
        "Other",
    ] | None = None

    property_street: str | None = None
    property_city: str | None = None
    property_state: str | None = None
    property_zip: str | None = None
    property_county: str | None = None

    occupancy_type: Literal[
        "Primary Residence",
        "Second Home",
        "Investment Property",
        "FHA Secondary Residence",
    ] | None = None

    number_of_units: int | None = Field(
        default=None,
        ge=1,
    )

    property_value: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )


class PropertyDetails(BaseModel):
    """Additional property characteristics."""

    model_config = ConfigDict(
        extra="forbid",
    )

    mixed_use_property: bool | None = None
    manufactured_home: bool | None = None


class GiftGrantInformation(BaseModel):
    """One gift or grant used for the mortgage transaction."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    gift_type: Literal[
        "Cash Gift",
        "Gift of Equity",
        "Grant",
    ] | None = None

    deposited: bool | None = None
    source: str | None = None

    cash_or_market_value: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )


class PageThreeData(BaseModel):
    """Validated business information extracted from Page 3."""

    model_config = ConfigDict(
        extra="forbid",
    )

    real_estate_information: RealEstateInformation
    loan_information: LoanInformation
    property_details: PropertyDetails
    gift_information: GiftGrantInformation