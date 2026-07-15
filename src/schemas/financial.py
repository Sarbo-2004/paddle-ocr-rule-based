from decimal import Decimal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class Asset(BaseModel):
    """One financial asset account."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    account_type: str | None = None
    financial_institution: str | None = None
    account_number: str | None = None

    market_value: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )


class AssetInformation(BaseModel):
    """Asset accounts and their total value."""

    model_config = ConfigDict(
        extra="forbid",
    )

    assets: list[Asset] = Field(
        default_factory=list,
    )

    total_assets: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    calculated_total_assets: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
        exclude=True,
    )

    total_matches: bool | None = Field(
        default=None,
        exclude=True,
    )

    @model_validator(mode="after")
    def calculate_and_compare_total(
        self,
    ) -> "AssetInformation":
        """
        Calculate the sum of extracted asset rows and compare it
        with the printed total from the document.
        """

        market_values = [
            asset.market_value
            for asset in self.assets
            if asset.market_value is not None
        ]

        if market_values:
            self.calculated_total_assets = sum(
                market_values,
                start=Decimal("0.00"),
            )

        if (
            self.total_assets is not None
            and self.calculated_total_assets is not None
        ):
            self.total_matches = (
                self.total_assets
                == self.calculated_total_assets
            )

        return self


class OtherAsset(BaseModel):
    """One other asset or credit entry."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    asset_type: str | None = None
    source: str | None = None

    cash_or_market_value: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )


class OtherAssetInformation(BaseModel):
    """Other assets and credits section."""

    model_config = ConfigDict(
        extra="forbid",
    )

    other_assets_present: bool | None = None

    other_assets: list[OtherAsset] = Field(
        default_factory=list,
    )


class Liability(BaseModel):
    """One borrower liability account."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    account_type: str | None = None
    company_name: str | None = None
    account_number: str | None = None

    unpaid_balance: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    monthly_payment: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    paid_before_closing: bool | None = None


class LiabilityInformation(BaseModel):
    """All liability rows extracted from Pages 2 and 3."""

    model_config = ConfigDict(
        extra="forbid",
    )

    liabilities: list[Liability] = Field(
        default_factory=list,
    )


class LiabilitySummary(BaseModel):
    """Calculated liability totals."""

    model_config = ConfigDict(
        extra="forbid",
    )

    total_unpaid_balance: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )

    total_monthly_debt_payment: Decimal | None = Field(
        default=None,
        ge=0,
        decimal_places=2,
    )


class FinancialInformation(BaseModel):
    """Complete assets and liabilities information."""

    model_config = ConfigDict(
        extra="forbid",
    )

    asset_information: AssetInformation
    other_asset_information: OtherAssetInformation
    liability_information: LiabilityInformation
    liability_summary: LiabilitySummary