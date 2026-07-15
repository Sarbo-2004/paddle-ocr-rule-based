from pathlib import Path


PROJECT_NAME = "mortgage_pdf_extractor"

DIRECTORIES = [
    "input",
    "output",
    "output/debug",
    "models",
    "config",
    "src",
    "src/schemas",
    "src/ingestion",
    "src/image_processing",
    "src/extraction",
    "src/classification",
    "src/field_mapping",
    "src/normalization",
    "src/confidence",
    "src/validation",
    "src/pipeline",
    "tests",
    "ground_truth",
]

FILES = [
    ".gitignore",
    "README.md",
    "requirements.txt",
    "pyproject.toml",

    "config/settings.yaml",
    "config/page_1_fields.yaml",
    "config/page_2_fields.yaml",
    "config/page_3_fields.yaml",

    "src/__init__.py",
    "src/main.py",

    "src/schemas/__init__.py",
    "src/schemas/document.py",
    "src/schemas/borrower.py",
    "src/schemas/financial.py",
    "src/schemas/loan.py",
    "src/schemas/metadata.py",
    "src/schemas/application.py",

    "src/ingestion/__init__.py",
    "src/ingestion/pdf_reader.py",

    "src/image_processing/__init__.py",
    "src/image_processing/image_preprocessor.py",
    "src/image_processing/image_quality.py",
    "src/image_processing/deskew.py",
    "src/image_processing/checkbox_detector.py",
    "src/image_processing/radio_detector.py",
    "src/image_processing/table_line_detector.py",

    "src/extraction/__init__.py",
    "src/extraction/native_pdf_extractor.py",
    "src/extraction/paddleocr_extractor.py",
    "src/extraction/table_extractor.py",
    "src/extraction/extraction_router.py",

    "src/classification/__init__.py",
    "src/classification/page_classifier.py",

    "src/field_mapping/__init__.py",
    "src/field_mapping/anchor_matcher.py",
    "src/field_mapping/spatial_extractor.py",
    "src/field_mapping/control_label_matcher.py",
    "src/field_mapping/field_extractor.py",

    "src/normalization/__init__.py",
    "src/normalization/currency.py",
    "src/normalization/dates.py",
    "src/normalization/phones.py",
    "src/normalization/text.py",

    "src/confidence/__init__.py",
    "src/confidence/confidence_calculator.py",

    "src/validation/__init__.py",
    "src/validation/application_validator.py",

    "src/pipeline/__init__.py",
    "src/pipeline/extraction_pipeline.py",

    "tests/__init__.py",
    "tests/test_pdf_reader.py",
    "tests/test_normalization.py",
    "tests/test_schemas.py",
    "tests/test_field_extraction.py",
    "tests/test_pipeline.py",

    "ground_truth/.gitkeep",
    "input/.gitkeep",
    "output/.gitkeep",
    "output/debug/.gitkeep",
    "models/.gitkeep",
]


def create_project() -> None:
    project_root = Path(PROJECT_NAME)

    project_root.mkdir(parents=True, exist_ok=True)

    for directory in DIRECTORIES:
        directory_path = project_root / directory
        directory_path.mkdir(parents=True, exist_ok=True)

    for file_name in FILES:
        file_path = project_root / file_name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.touch(exist_ok=True)

    print(f"Project created successfully: {project_root.resolve()}")
    print(f"Directories created: {len(DIRECTORIES)}")
    print(f"Files created: {len(FILES)}")


if __name__ == "__main__":
    create_project()