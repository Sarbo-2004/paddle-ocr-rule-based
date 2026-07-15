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


class PageOneData(BaseModel):
    """Validated business information extracted from Page 1."""

    model_config = ConfigDict(
        extra="forbid",
    )

    borrower_information: BorrowerInformation
    contact_information: ContactInformation
    address_information: AddressInformation
    employment_information: EmploymentInformation
    income_information: IncomeInformation