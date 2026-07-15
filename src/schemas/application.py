from pydantic import BaseModel, ConfigDict

from src.schemas.borrower import (
    AddressInformation,
    BorrowerInformation,
    ContactInformation,
)
from src.schemas.employment import (
    EmploymentInformation,
    IncomeInformation,
)
from src.schemas.financial import (
    Asset,
    Liability,
    LiabilitySummary,
    OtherAsset,
)
from src.schemas.loan import (
    GiftGrantInformation,
    LoanInformation,
    PropertyDetails,
    RealEstateInformation,
)


class LoanApplication(BaseModel):
    """
    Final validated mortgage loan application.

    This schema combines information extracted from the first
    three pages of the scanned mortgage application.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    borrower_information: BorrowerInformation
    contact_information: ContactInformation
    address_information: AddressInformation
    employment_information: EmploymentInformation
    income_information: IncomeInformation

    assets: list[Asset]
    total_assets: float | None = None

    other_assets_present: bool | None = None
    other_assets: list[OtherAsset]

    liabilities: list[Liability]
    liability_summary: LiabilitySummary

    real_estate_information: RealEstateInformation
    loan_information: LoanInformation
    property_details: PropertyDetails
    gift_information: GiftGrantInformation