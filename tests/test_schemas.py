from src.schemas import (
    BoundingBox,
    DocumentPage,
    TextElement,
)


def test_document_page_schema() -> None:
    page = DocumentPage(
        page_number=1,
        width=612,
        height=792,
        rotation=0,
        extraction_source="rendered",
        image_path="output/debug/page_1.png",
    )

    assert page.page_number == 1
    assert page.extraction_source == "rendered"
    assert page.image_path.name == "page_1.png"
    assert page.text == ""
    assert page.text_elements == []
    assert page.average_confidence is None


def test_paddleocr_text_element_schema() -> None:
    element = TextElement(
        text="Kelly Borne",
        confidence=0.97,
        bounding_box=BoundingBox(
            x1=100,
            y1=50,
            x2=250,
            y2=80,
        ),
        page_number=1,
    )

    assert element.text == "Kelly Borne"
    assert element.source == "paddleocr"
    assert element.confidence == 0.97



from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.schemas import (
    AddressInformation,
    BorrowerInformation,
    ContactInformation,
    EmploymentInformation,
    IncomeInformation,
    PageOneData,
)


def test_page_one_data_schema() -> None:
    page_one_data = PageOneData(
        borrower_information=BorrowerInformation(
            borrower_name="Kelly Borne",
            social_security_number="298-64-3572",
            date_of_birth=date(1971, 11, 16),
            citizenship_status="U.S. Citizen",
            alternate_names=None,
            credit_type="Individual",
            total_borrowers=1,
            marital_status="Unmarried",
            number_of_dependents=0,
        ),
        contact_information=ContactInformation(
            home_phone="(614) 946-7438",
            cell_phone=None,
            work_phone=None,
            email="kelly.borne@terracon.com",
        ),
        address_information=AddressInformation(
            street="524 Foxtrail Circle West",
            city="Westerville",
            state="OH",
            zip="43081",
            country="United States",
            years_at_address=7,
            months_at_address=0,
            housing_type="Rent",
        ),
        employment_information=EmploymentInformation(
            employer_name="Terracon Consultants, Inc.",
            employer_street="800 Morrison Road",
            employer_city="Columbus",
            employer_state="OH",
            employer_zip="43230",
            position_title="Marketing Specialist",
            employment_start_date=date(2016, 4, 9),
            years_in_profession=6,
            months_in_profession=0,
        ),
        income_information=IncomeInformation(
            base_income=Decimal("4750.01"),
            overtime_income=Decimal("0.00"),
            bonus_income=Decimal("0.00"),
            commission_income=Decimal("0.00"),
            military_income=Decimal("0.00"),
            other_income=Decimal("0.00"),
            total_monthly_income=Decimal("4750.01"),
        ),
    )

    assert (
        page_one_data.borrower_information.borrower_name
        == "Kelly Borne"
    )

    assert (
        page_one_data.borrower_information.date_of_birth
        == date(1971, 11, 16)
    )

    assert (
        page_one_data.contact_information.email
        == "kelly.borne@terracon.com"
    )

    assert (
        page_one_data.income_information.base_income
        == Decimal("4750.01")
    )

    assert (
        page_one_data.address_information.years_at_address
        == 7
    )


def test_page_one_json_serialization() -> None:
    page_one_data = PageOneData(
        borrower_information=BorrowerInformation(
            borrower_name="Kelly Borne",
        ),
        contact_information=ContactInformation(),
        address_information=AddressInformation(),
        employment_information=EmploymentInformation(),
        income_information=IncomeInformation(
            base_income=Decimal("4750.01"),
        ),
    )

    serialized_data = page_one_data.model_dump(
        mode="json",
    )

    assert (
        serialized_data["borrower_information"]["borrower_name"]
        == "Kelly Borne"
    )

    assert (
        serialized_data["income_information"]["base_income"]
        == "4750.01"
    )


def test_invalid_dependents_are_rejected() -> None:
    with pytest.raises(ValidationError):
        BorrowerInformation(
            number_of_dependents=-1,
        )


def test_invalid_months_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AddressInformation(
            months_at_address=12,
        )


def test_invalid_email_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ContactInformation(
            email="not-an-email",
        )


def test_invalid_income_is_rejected() -> None:
    with pytest.raises(ValidationError):
        IncomeInformation(
            base_income=Decimal("-100.00"),
        )


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        BorrowerInformation(
            borrower_name="Kelly Borne",
            unknown_field="unexpected",
        )



from src.schemas import (
    Asset,
    AssetInformation,
    FinancialInformation,
    Liability,
    LiabilityInformation,
    LiabilitySummary,
    OtherAssetInformation,
)


def test_asset_information_schema() -> None:
    asset_information = AssetInformation(
        assets=[
            Asset(
                account_type="Checking",
                financial_institution="Chase",
                account_number="159036580",
                market_value=Decimal("536.73"),
            ),
            Asset(
                account_type="Savings",
                financial_institution="Chase",
                account_number="3869627738",
                market_value=Decimal("10415.37"),
            ),
        ],
        total_assets=Decimal("10952.10"),
    )

    assert len(asset_information.assets) == 2

    assert (
        asset_information.calculated_total_assets
        == Decimal("10952.10")
    )

    assert asset_information.total_matches is True


def test_asset_total_mismatch_is_detected() -> None:
    asset_information = AssetInformation(
        assets=[
            Asset(
                account_type="Checking",
                market_value=Decimal("100.00"),
            ),
            Asset(
                account_type="Savings",
                market_value=Decimal("200.00"),
            ),
        ],
        total_assets=Decimal("400.00"),
    )

    assert (
        asset_information.calculated_total_assets
        == Decimal("300.00")
    )

    assert asset_information.total_matches is False


def test_liability_information_schema() -> None:
    liability_information = LiabilityInformation(
        liabilities=[
            Liability(
                account_type="Installment",
                company_name="U S DEPT OF ED/GSL/ATL",
                account_number="39427776",
                unpaid_balance=Decimal("32680.00"),
                monthly_payment=Decimal("326.80"),
                paid_before_closing=False,
            ),
            Liability(
                account_type="Revolving",
                company_name="CREDIT ONE BANK NA",
                account_number="2248",
                unpaid_balance=Decimal("698.00"),
                monthly_payment=Decimal("35.00"),
                paid_before_closing=False,
            ),
        ]
    )

    assert len(liability_information.liabilities) == 2

    assert (
        liability_information.liabilities[0].unpaid_balance
        == Decimal("32680.00")
    )


def test_financial_information_schema() -> None:
    financial_information = FinancialInformation(
        asset_information=AssetInformation(
            assets=[
                Asset(
                    account_type="Checking",
                    financial_institution="Chase",
                    account_number="159036580",
                    market_value=Decimal("536.73"),
                )
            ],
            total_assets=Decimal("536.73"),
        ),
        other_asset_information=OtherAssetInformation(
            other_assets_present=False,
            other_assets=[],
        ),
        liability_information=LiabilityInformation(
            liabilities=[]
        ),
        liability_summary=LiabilitySummary(
            total_unpaid_balance=Decimal("0.00"),
            total_monthly_debt_payment=Decimal("0.00"),
        ),
    )

    assert (
        financial_information
        .asset_information
        .total_matches
        is True
    )

    assert (
        financial_information
        .other_asset_information
        .other_assets_present
        is False
    )


def test_negative_liability_balance_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Liability(
            unpaid_balance=Decimal("-100.00"),
        )

from src.schemas import (
    GiftGrantInformation,
    LoanInformation,
    PageThreeData,
    PropertyDetails,
    RealEstateInformation,
)


def test_page_three_data_schema() -> None:
    page_three_data = PageThreeData(
        real_estate_information=RealEstateInformation(
            owns_real_estate=False,
            property_count=0,
        ),
        loan_information=LoanInformation(
            loan_amount=Decimal("85500.00"),
            loan_purpose="Purchase",
            property_street="524 Fox Trail Cir W",
            property_city="Westerville",
            property_state="OH",
            property_zip="43081",
            property_county="Franklin",
            occupancy_type="Primary Residence",
            number_of_units=1,
            property_value=Decimal("107000.00"),
        ),
        property_details=PropertyDetails(
            mixed_use_property=False,
            manufactured_home=False,
        ),
        gift_information=GiftGrantInformation(
            gift_type="Gift of Equity",
            deposited=False,
            source="Parent",
            cash_or_market_value=Decimal("21500.00"),
        ),
    )

    assert (
        page_three_data
        .real_estate_information
        .owns_real_estate
        is False
    )

    assert (
        page_three_data
        .real_estate_information
        .property_count
        == 0
    )

    assert (
        page_three_data
        .loan_information
        .loan_amount
        == Decimal("85500.00")
    )

    assert (
        page_three_data
        .loan_information
        .loan_purpose
        == "Purchase"
    )

    assert (
        page_three_data
        .loan_information
        .property_value
        == Decimal("107000.00")
    )

    assert (
        page_three_data
        .gift_information
        .cash_or_market_value
        == Decimal("21500.00")
    )


def test_page_three_json_serialization() -> None:
    page_three_data = PageThreeData(
        real_estate_information=RealEstateInformation(
            owns_real_estate=False,
            property_count=0,
        ),
        loan_information=LoanInformation(
            loan_amount=Decimal("85500.00"),
            loan_purpose="Purchase",
        ),
        property_details=PropertyDetails(
            mixed_use_property=False,
            manufactured_home=False,
        ),
        gift_information=GiftGrantInformation(
            gift_type="Gift of Equity",
            deposited=False,
            source="Parent",
            cash_or_market_value=Decimal("21500.00"),
        ),
    )

    serialized_data = page_three_data.model_dump(
        mode="json",
    )

    assert (
        serialized_data["loan_information"]["loan_amount"]
        == "85500.00"
    )

    assert (
        serialized_data["property_details"]["mixed_use_property"]
        is False
    )

    assert (
        serialized_data["gift_information"]["cash_or_market_value"]
        == "21500.00"
    )


def test_invalid_property_count_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RealEstateInformation(
            owns_real_estate=False,
            property_count=-1,
        )


def test_invalid_number_of_units_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LoanInformation(
            number_of_units=0,
        )


def test_negative_loan_amount_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LoanInformation(
            loan_amount=Decimal("-85500.00"),
        )


def test_invalid_loan_purpose_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LoanInformation(
            loan_purpose="Construction",
        )


def test_invalid_occupancy_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LoanInformation(
            occupancy_type="Rental",
        )


def test_negative_gift_value_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GiftGrantInformation(
            cash_or_market_value=Decimal("-100.00"),
        )


def test_unknown_page_three_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PropertyDetails(
            mixed_use_property=False,
            unexpected_field=True,
        )

from src.schemas import LoanApplication


def test_final_loan_application_schema() -> None:
    application = LoanApplication(
        borrower_information=BorrowerInformation(
            borrower_name="Kelly Borne",
            date_of_birth=date(1971, 11, 16),
            citizenship_status="U.S. Citizen",
            credit_type="Individual",
            total_borrowers=1,
            marital_status="Unmarried",
            number_of_dependents=0,
        ),
        contact_information=ContactInformation(
            email="kelly@example.com",
        ),
        address_information=AddressInformation(
            street="524 Fox Trail Cir W",
            city="Westerville",
            state="OH",
            zip="43081",
            country="United States",
            years_at_address=7,
            months_at_address=0,
            housing_type="Rent",
        ),
        employment_information=EmploymentInformation(
            employer_name="Terracon Consultants, Inc.",
        ),
        income_information=IncomeInformation(
            base_income=Decimal("4750.01"),
            total_monthly_income=Decimal("4750.01"),
        ),
        assets=[
            Asset(
                account_type="Checking",
                financial_institution="Chase",
                account_number="159036580",
                market_value=Decimal("536.73"),
            ),
            Asset(
                account_type="Savings",
                financial_institution="Chase",
                account_number="3869627738",
                market_value=Decimal("10415.37"),
            ),
        ],
        total_assets=10952.10,
        other_assets_present=False,
        other_assets=[],
        liabilities=[
            Liability(
                account_type="Installment",
                company_name="Example Company",
                account_number="1234",
                unpaid_balance=Decimal("1000.00"),
                monthly_payment=Decimal("100.00"),
                paid_before_closing=False,
            )
        ],
        liability_summary=LiabilitySummary(
            total_unpaid_balance=Decimal("1000.00"),
            total_monthly_debt_payment=Decimal("100.00"),
        ),
        real_estate_information=RealEstateInformation(
            owns_real_estate=False,
            property_count=0,
        ),
        loan_information=LoanInformation(
            loan_amount=Decimal("85500.00"),
            loan_purpose="Purchase",
            property_street="524 Fox Trail Cir W",
            property_city="Westerville",
            property_state="OH",
            property_zip="43081",
            property_county="Franklin",
            occupancy_type="Primary Residence",
            number_of_units=1,
            property_value=Decimal("107000.00"),
        ),
        property_details=PropertyDetails(
            mixed_use_property=False,
            manufactured_home=False,
        ),
        gift_information=GiftGrantInformation(
            gift_type="Gift of Equity",
            deposited=False,
            source="Parent",
            cash_or_market_value=Decimal("21500.00"),
        ),
    )

    assert (
        application.borrower_information.borrower_name
        == "Kelly Borne"
    )

    assert len(application.assets) == 2
    assert len(application.liabilities) == 1
    assert application.total_assets == 10952.10

    assert (
        application.loan_information.loan_amount
        == Decimal("85500.00")
    )


def test_final_application_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        LoanApplication(
            borrower_information=BorrowerInformation(),
            contact_information=ContactInformation(),
            address_information=AddressInformation(),
            employment_information=EmploymentInformation(),
            income_information=IncomeInformation(),
            assets=[],
            total_assets=None,
            other_assets_present=None,
            other_assets=[],
            liabilities=[],
            liability_summary=LiabilitySummary(),
            real_estate_information=RealEstateInformation(),
            loan_information=LoanInformation(),
            property_details=PropertyDetails(),
            gift_information=GiftGrantInformation(),
            unexpected_field="invalid",
        )