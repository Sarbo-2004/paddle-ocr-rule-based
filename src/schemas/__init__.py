from src.schemas.application import LoanApplication
from src.schemas.borrower import (
    AddressInformation,
    BorrowerInformation,
    ContactInformation,
)
from src.schemas.document import (
    BoundingBox,
    DocumentPage,
    ExtractedTable,
    TextElement,
)
from src.schemas.employment import (
    EmploymentInformation,
    IncomeInformation,
)
from src.schemas.financial import (
    Asset,
    AssetInformation,
    FinancialInformation,
    Liability,
    LiabilityInformation,
    LiabilitySummary,
    OtherAsset,
    OtherAssetInformation,
)
from src.schemas.loan import (
    GiftGrantInformation,
    LoanInformation,
    PageThreeData,
    PropertyDetails,
    RealEstateInformation,
)
from src.schemas.page_one import PageOneData
from src.schemas.control import (
    ControlFieldResult,
    ControlOptionEvidence,
)

__all__ = [
    # Document schemas
    "BoundingBox",
    "TextElement",
    "ExtractedTable",
    "DocumentPage",

    # Page 1 schemas
    "BorrowerInformation",
    "ContactInformation",
    "AddressInformation",
    "EmploymentInformation",
    "IncomeInformation",
    "PageOneData",

    # Financial schemas
    "Asset",
    "AssetInformation",
    "OtherAsset",
    "OtherAssetInformation",
    "Liability",
    "LiabilityInformation",
    "LiabilitySummary",
    "FinancialInformation",

    # Page 3 schemas
    "RealEstateInformation",
    "LoanInformation",
    "PropertyDetails",
    "GiftGrantInformation",
    "PageThreeData",

    # Final application schema
    "LoanApplication",

    
    "ControlOptionEvidence",
    "ControlFieldResult",

]