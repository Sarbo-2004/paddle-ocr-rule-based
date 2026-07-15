from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class ControlOptionEvidence(BaseModel):
    """
    Evidence collected for one configured control option.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    value: Any
    matched_alias: str | None = None
    source_text: str | None = None
    page_number: int = Field(
        ge=1,
        le=3,
    )

    ocr_state: Literal[
        "selected",
        "unselected",
        "unknown",
        "not_found",
    ]

    visual_state: Literal[
        "selected",
        "unselected",
        "uncertain",
        "not_found",
        "not_checked",
    ] = "not_checked"

    label_similarity: float = Field(
        ge=0.0,
        le=1.0,
    )

    visual_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )


class ControlFieldResult(BaseModel):
    """
    Final result for one checkbox or radio-button field.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    field_name: str
    value: Any = None

    status: Literal[
        "resolved",
        "inferred_by_elimination",
        "resolved_by_visual_fallback",
        "requires_review",
        "field_not_found",
        "page_mismatch",
    ]

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    method: Literal[
        "ocr_marker",
        "ocr_elimination",
        "opencv",
        "unresolved",
    ]

    evidence: list[ControlOptionEvidence] = Field(
        default_factory=list,
    )

    warnings: list[str] = Field(
        default_factory=list,
    )