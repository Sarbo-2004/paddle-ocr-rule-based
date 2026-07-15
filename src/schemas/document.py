from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BoundingBox(BaseModel):
    """Coordinates of an element on the rendered page image."""

    model_config = ConfigDict(extra="forbid")

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_coordinates(self) -> "BoundingBox":
        if self.x2 <= self.x1:
            raise ValueError("x2 must be greater than x1")

        if self.y2 <= self.y1:
            raise ValueError("y2 must be greater than y1")

        return self


class TextElement(BaseModel):
    """A text line or word recognized by PaddleOCR."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: BoundingBox
    page_number: int = Field(ge=1, le=3)
    source: Literal["paddleocr"] = "paddleocr"


class ExtractedTable(BaseModel):
    """A table extracted from a scanned document page."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1, le=3)
    table_index: int = Field(ge=0)
    bounding_box: BoundingBox | None = None

    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)

    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class DocumentPage(BaseModel):
    """
    Standard representation of one scanned PDF page.

    Status flow:
        rendered -> preprocessed -> paddleocr
    """

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1, le=3)

    # Original PDF-page dimensions
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    rotation: int = 0

    extraction_source: Literal[
        "rendered",
        "preprocessed",
        "paddleocr",
    ] = "rendered"

    image_path: Path
    processed_image_path: Path | None = None

    text: str = ""
    text_elements: list[TextElement] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)

    average_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )