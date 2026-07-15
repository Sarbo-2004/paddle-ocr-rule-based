import re
from pathlib import Path
from typing import Any, Literal

import yaml
from rapidfuzz import fuzz

from src.image_processing import (
    detect_control_near_label,
    load_grayscale_image,
)
from src.schemas import (
    ControlFieldResult,
    ControlOptionEvidence,
    DocumentPage,
    TextElement,
)


OCRControlState = Literal[
    "selected",
    "unselected",
    "unknown",
    "not_found",
]


# Use tuples because marker order matters.
# Multi-character markers must be checked before single-character ones.
SELECTED_MARKERS = (
    "[x]",
    "[X]",
    "☑",
    "☒",
    "●",
    "◉",
    "■",
    "✓",
    "✔",
    "©",
)

EMPTY_MARKERS = (
    "[ ]",
    "☐",
    "○",
    "口",
    "O",
    "o",
    "0",
)


def normalize_control_text(
    value: str,
) -> str:
    """
    Normalize control text while preserving checkbox and radio symbols.

    Examples:
        "O  Married" -> "O Married"
        "NO OYES" -> "NO OYES"
        "©I am applying..." -> "©I am applying..."
    """

    if not isinstance(value, str):
        return ""

    normalized = value.replace("–", "-")
    normalized = normalized.replace("—", "-")

    # Preserve brackets because [x] and [ ] may represent controls.
    normalized = re.sub(
        r"[.,:;!?(){}]",
        " ",
        normalized,
    )

    return " ".join(
        normalized.strip().split()
    )


def remove_leading_control_marker(
    value: str,
) -> str:
    """
    Remove one leading checkbox/radio marker for alias matching.

    This function is used only for label matching. Marker information
    remains available in the original OCR source text.
    """

    normalized = normalize_control_text(
        value
    )

    stripped = normalized.lstrip()

    for marker in (
        *SELECTED_MARKERS,
        *EMPTY_MARKERS,
    ):
        if stripped.startswith(marker):
            return stripped[
                len(marker):
            ].lstrip()

    return stripped


def normalize_for_matching(
    value: str,
) ->str:
    """Normalize text for opt*on-label and section matching."""

    normalized = remove_leading_control_marker(
        value
    )

    normalized = re.sub(
        r"[^\w\s/-]",
        " ",
        normalized,
    )

    return " ".join(
        normalized.lower().split()
    )


def load_control_configuration(
    config_path: str | Path = (
        "config/control_fields.yaml"
    ),
) -> dict[str, Any]:
    """Load and validate the control-field YAML configuration."""

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Control configuration not found: "
            f"{config_path.resolve()}"
        )

    if not config_path.is_file():
        raise ValueError(
            f"Control configuration path is not a file: "
            f"{config_path.resolve()}"
        )

    with config_path.open(
        mode="r",
        encoding="utf-8",
    ) as config_file:
        configuration = yaml.safe_load(
            config_file
        )

    if not isinstance(configuration, dict):
        raise ValueError(
            "Control configuration root must be a mapping."
        )

    fields = configuration.get("fields")

    if not isinstance(fields, dict):
        raise ValueError(
            "Control configuration must contain "
            "a 'fields' mapping."
        )

    return configuration


def find_section_element(
    page: DocumentPage,
    section_aliases: list[str],
) -> TextElement | None:
    """
    Find the OCR element that best matches a configured section label.
    """

    best_candidate: tuple[
        float,
        TextElement,
    ] | None = None

    for element in page.text_elements:
        normalized_element = normalize_for_matching(
            element.text
        )

        if not normalized_element:
            continue

        for alias in section_aliases:
            normalized_alias = normalize_for_matching(
                alias
            )

            if not normalized_alias:
                continue

            similarity = fuzz.partial_ratio(
                normalized_element,
                normalized_alias,
            )

            if similarity < 85:
                continue

            score = similarity / 100.0

            if (
                best_candidate is None
                or score > best_candidate[0]
            ):
                best_candidate = (
                    score,
                    element,
                )

    if best_candidate is None:
        return None

    return best_candidate[1]


def get_candidate_elements(
    page: DocumentPage,
    section_aliases: list[str] | None,
) -> list:
    """
    Return OCR elements that may contain configured options.

    If section aliases are configured, option matching begins from the
    matching section heading. This reduces matches from unrelated parts
    of the page.
    """

    if not section_aliases:
        return page.text_elements

    section_element = find_section_element(
        page=page,
        section_aliases=section_aliases,
    )

    if section_element is None:
        return page.text_elements

    section_start_y = (
        section_element.bounding_box.y1
    )

    return [
        element
        for element in page.text_elements
        if element.bounding_box.y1
        >= section_start_y
    ]


def find_alias_occurrences(
    source_text: str,
    alias: str,
) -> list:
    """
    Find all alias occurrences in an OCR element.

    This intentionally does not require word boundaries because OCR
    may merge controls and labels:

        NO OYES
        ODepositedNot Deposited
    """

    normalized_source = normalize_control_text(
        source_text
    ).lower()

    normalized_alias = normalize_control_text(
        alias
    ).lower()

    if not normalized_source or not normalized_alias:
        return []

    occurrences: list[int] = []
    start_index = 0

    while True:
        occurrence_index = normalized_source.find(
            normalized_alias,
            start_index,
        )

        if occurrence_index < 0:
            break

        occurrences.append(
            occurrence_index
        )

        start_index = (
            occurrence_index
            + max(
                1,
                len(normalized_alias),
            )
        )

    return occurrences


def marker_before_alias(
    source_text: str,
    occurrence_index: int,
) -> str | None:
    """
    Find a control marker directly before an option alias.

    Supported examples:
        O Married
        OMarried
        NO OYES
        ODepositedNot Deposited
    """

    normalized_source = normalize_control_text(
        source_text
    )

    prefix = normalized_source[
        :occurrence_index
    ].rstrip()

    if not prefix:
        return None

    # Check multi-character markers before single-character markers.
    for marker in (
        *SELECTED_MARKERS,
        *EMPTY_MARKERS,
    ):
        if prefix.endswith(marker):
            return marker

    return None


def interpret_ocr_option_state(
    source_text: str,
    alias: str,
) -> OCRControlState:
    """
    Interpret generic OCR marker evidence for one option.

    Supported examples:
        ©Individual                 -> selected
        O Joint                    -> unselected
        ODepositedNot Deposited:
            Deposited              -> unselected
            Not Deposited          -> unknown
        NO OYES:
            No                     -> unknown
            Yes                    -> unselected

    A marker at the beginning of an OCR element applies only to the
    option beginning immediately after that marker. It does not apply
    to every option that appears later in the same merged OCR text.
    """

    normalized_source = normalize_control_text(
        source_text
    )

    normalized_alias = normalize_control_text(
        alias
    )

    if not normalized_source or not normalized_alias:
        return "not_found"

    source_lower = normalized_source.lower()
    alias_lower = normalized_alias.lower()

    occurrences = find_alias_occurrences(
        source_text=normalized_source,
        alias=normalized_alias,
    )

    if not occurrences:
        return "not_found"

    stripped_source = normalized_source.lstrip()

    # ---------------------------------------------------------------
    # Check a marker at the beginning of the complete OCR element.
    #
    # The marker applies only when the text immediately after the
    # marker begins with the current alias.
    # ---------------------------------------------------------------

    for marker in SELECTED_MARKERS:
        if not stripped_source.startswith(marker):
            continue

        remainder = stripped_source[
            len(marker):
        ].lstrip()

        if remainder.lower().startswith(
            alias_lower
        ):
            return "selected"

    for marker in EMPTY_MARKERS:
        if not stripped_source.startswith(marker):
            continue

        remainder = stripped_source[
            len(marker):
        ].lstrip()

        if remainder.lower().startswith(
            alias_lower
        ):
            return "unselected"

    # ---------------------------------------------------------------
    # Check markers immediately before alias occurrences elsewhere
    # inside merged OCR text.
    # ---------------------------------------------------------------

    detected_states: list[
        OCRControlState
    ] = []

    for occurrence_index in occurrences:
        marker = marker_before_alias(
            source_text=normalized_source,
            occurrence_index=occurrence_index,
        )

        if marker in SELECTED_MARKERS:
            detected_states.append(
                "selected"
            )

        elif marker in EMPTY_MARKERS:
            detected_states.append(
                "unselected"
            )

        else:
            detected_states.append(
                "unknown"
            )

    if "selected" in detected_states:
        return "selected"

    if "unselected" in detected_states:
        return "unselected"

    return "unknown"


def choose_best_option_element(
    elements: list[TextElement],
    aliases: list[str],
) -> tuple[
    TextElement | None,
    str | None,
    float,
]:
    """
    Find the OCR element most likely to represent one option.

    Exact, suffix, and short matches are preferred over explanatory
    sentences or table headers.
    """

    candidates: list[
        tuple[
            float,
            TextElement,
            str,
        ]
    ] = []

    for element in elements:
        normalized_element = normalize_for_matching(
            element.text
        )

        if not normalized_element:
            continue

        for alias in aliases:
            if not isinstance(alias, str):
                continue

            normalized_alias = normalize_for_matching(
                alias
            )

            if not normalized_alias:
                continue

            exact_match = (
                normalized_element
                == normalized_alias
            )

            ends_with_match = (
                normalized_element.endswith(
                    normalized_alias
                )
            )

            contains_match = (
                normalized_alias
                in normalized_element
            )

            similarity = fuzz.ratio(
                normalized_element,
                normalized_alias,
            )

            if not (
                exact_match
                or ends_with_match
                or contains_match
                or similarity >= 82
            ):
                continue

            if exact_match:
                base_score = 1.0

            elif ends_with_match:
                base_score = 0.95

            elif contains_match:
                base_score = 0.90

            else:
                base_score = (
                    similarity / 100.0
                )

            length_difference = abs(
                len(normalized_element)
                - len(normalized_alias)
            )

            length_penalty = min(
                0.30,
                length_difference * 0.005,
            )

            final_score = max(
                0.0,
                base_score - length_penalty,
            )

            candidates.append(
                (
                    final_score,
                    element,
                    alias,
                )
            )

    if not candidates:
        return None, None, 0.0

    # Highest score first. If scores are equal, prefer the shorter OCR
    # element because option labels are usually shorter than explanatory
    # sentences.
    candidates.sort(
        key=lambda candidate: (
            candidate[0],
            -len(candidate[1].text),
        ),
        reverse=True,
    )

    score, element, alias = candidates[0]

    return (
        element,
        alias,
        round(score, 4),
    )


def resolve_from_ocr(
    field_name: str,
    option_evidence: list[
        ControlOptionEvidence
    ],
) -> ControlFieldResult | None:
    """
    Resolve a mutually exclusive control group from OCR evidence.

    Generic rules:
        1. Exactly one selected OCR marker resolves the field.
        2. Multiple selected markers are a conflict.
        3. If all options except one are explicitly unselected, infer
           the remaining option.
        4. Otherwise, return None and allow visual fallback.
    """

    selected_options = [
        evidence
        for evidence in option_evidence
        if evidence.ocr_state
        == "selected"
    ]

    if len(selected_options) == 1:
        selected = selected_options[0]

        confidence = round(
            min(
                0.99,
                0.85
                + selected.label_similarity
                * 0.14,
            ),
            4,
        )

        return ControlFieldResult(
            field_name=field_name,
            value=selected.value,
            status="resolved",
            confidence=confidence,
            method="ocr_marker",
            evidence=option_evidence,
            warnings=[],
        )

    if len(selected_options) > 1:
        # Do not guess when OCR reports multiple selected options.
        return None

    unselected_options = [
        evidence
        for evidence in option_evidence
        if evidence.ocr_state
        == "unselected"
    ]

    remaining_options = [
        evidence
        for evidence in option_evidence
        if evidence.ocr_state
        in {
            "unknown",
            "not_found",
        }
    ]

    if (
        len(remaining_options) == 1
        and len(unselected_options)
        == len(option_evidence) - 1
    ):
        remaining = remaining_options[0]

        confidence = round(
            min(
                0.90,
                0.68
                + remaining.label_similarity
                * 0.20,
            ),
            4,
        )

        warnings = []

        if remaining.ocr_state == "not_found":
            warnings.append(
                "Selected option was inferred because all other "
                "configured options were explicitly unselected, "
                "but its own label was not found."
            )

        return ControlFieldResult(
            field_name=field_name,
            value=remaining.value,
            status="inferred_by_elimination",
            confidence=confidence,
            method="ocr_elimination",
            evidence=option_evidence,
            warnings=warnings,
        )

    return None


def apply_visual_fallback(
    page: DocumentPage,
    option_evidence: list[
        ControlOptionEvidence
    ],
    matched_elements: dict[
        str,
        TextElement,
    ],
) -> list:
    """
    Apply OpenCV when OCR evidence cannot resolve the group.

    The original rendered page is preferred because OCR preprocessing
    can alter thin control borders.
    """

    image_path = Path(
        page.image_path
    )

    if not image_path.exists():
        if page.processed_image_path is None:
            return option_evidence

        image_path = Path(
            page.processed_image_path
        )

    if not image_path.exists():
        return option_evidence

    image = load_grayscale_image(
        image_path
    )

    updated_evidence: list[
        ControlOptionEvidence
    ] = []

    for evidence in option_evidence:
        element = matched_elements.get(
            str(evidence.value)
        )

        if element is None:
            updated_evidence.append(
                evidence
            )
            continue

        detection = detect_control_near_label(
            image=image,
            label_box=element.bounding_box,
        )

        updated_evidence.append(
            evidence.model_copy(
                update={
                    "visual_state": (
                        detection.state
                    ),
                    "visual_confidence": (
                        round(
                            detection.confidence,
                            4,
                        )
                    ),
                }
            )
        )

    return updated_evidence


def resolve_from_visual(
    field_name: str,
    option_evidence: list[
        ControlOptionEvidence
    ],
) -> ControlFieldResult | None:
    """
    Conservatively resolve a control group using OpenCV evidence.

    Explicit OCR-unselected options cannot become selected through
    visual fallback. This protects against a visual false positive
    caused by merged OCR polygons.

    Exactly one eligible option must be visually selected.
    """

    eligible_options = [
        evidence
        for evidence in option_evidence
        if evidence.ocr_state
        != "unselected"
    ]

    visually_selected = [
        evidence
        for evidence in eligible_options
        if (
            evidence.visual_state
            == "selected"
            and evidence.visual_confidence
            >= 0.70
        )
    ]

    if len(visually_selected) != 1:
        return None

    selected = visually_selected[0]

    conflicting_options = [
        evidence
        for evidence in eligible_options
        if (
            evidence is not selected
            and evidence.visual_state
            == "selected"
            and evidence.visual_confidence
            >= 0.70
        )
    ]

    if conflicting_options:
        return None

    uncertain_count = sum(
        evidence.visual_state
        in {
            "uncertain",
            "not_found",
            "not_checked",
        }
        for evidence in eligible_options
        if evidence is not selected
    )

    confidence = min(
        0.92,
        selected.visual_confidence,
    )

    warnings = [
        (
            "Field was resolved using OpenCV because "
            "OCR marker evidence was insufficient."
        )
    ]

    if uncertain_count > 0:
        confidence = min(
            confidence,
            0.78,
        )

        warnings.append(
            (
                "One or more alternative options had "
                "uncertain or missing visual evidence."
            )
        )

    return ControlFieldResult(
        field_name=field_name,
        value=selected.value,
        status="resolved_by_visual_fallback",
        confidence=round(
            confidence,
            4,
        ),
        method="opencv",
        evidence=option_evidence,
        warnings=warnings,
    )


class ControlGroupExtractor:
    """
    Configuration-driven checkbox and radio-group extractor.

    The Python logic is independent of business fields. Page numbers,
    option aliases, and output values are loaded from YAML.
    """

    def __init__(
        self,
        config_path: str | Path = (
            "config/control_fields.yaml"
        ),
    ) -> None:
        configuration = load_control_configuration(
            config_path
        )

        self.fields = configuration["fields"]

    def extract(
        self,
        field_name: str,
        page: DocumentPage,
        use_visual_fallback: bool = True,
    ) -> ControlFieldResult:
        """Extract one configured control field."""

        field_config = self.fields.get(
            field_name
        )

        if not isinstance(field_config, dict):
            raise KeyError(
                f"Control field is not configured: "
                f"{field_name}"
            )

        configured_page = field_config.get(
            "page"
        )

        if configured_page != page.page_number:
            return ControlFieldResult(
                field_name=field_name,
                value=None,
                status="page_mismatch",
                confidence=0.0,
                method="unresolved",
                evidence=[],
                warnings=[
                    (
                        f"Field is configured for Page "
                        f"{configured_page}, but Page "
                        f"{page.page_number} was provided."
                    )
                ],
            )

        options = field_config.get(
            "options"
        )

        if not isinstance(options, list):
            raise ValueError(
                f"Control field '{field_name}' "
                "must contain an options list."
            )

        section_aliases = field_config.get(
            "section_aliases"
        )

        if not isinstance(
            section_aliases,
            list,
        ):
            section_aliases = None

        candidate_elements = get_candidate_elements(
            page=page,
            section_aliases=section_aliases,
        )

        evidence: list[
            ControlOptionEvidence
        ] = []

        matched_elements: dict[
            str,
            TextElement,
        ] = {}

        for option in options:
            if not isinstance(option, dict):
                continue

            option_value = option.get(
                "value"
            )

            aliases = option.get(
                "aliases",
                [],
            )

            if not isinstance(aliases, list):
                aliases = []

            aliases = [
                str(alias)
                for alias in aliases
                if isinstance(alias, str)
            ]

            (
                element,
                matched_alias,
                similarity,
            ) = choose_best_option_element(
                elements=candidate_elements,
                aliases=aliases,
            )

            if (
                element is None
                or matched_alias is None
            ):
                evidence.append(
                    ControlOptionEvidence(
                        value=option_value,
                        matched_alias=None,
                        source_text=None,
                        page_number=(
                            page.page_number
                        ),
                        ocr_state="not_found",
                        visual_state="not_checked",
                        label_similarity=0.0,
                        visual_confidence=0.0,
                    )
                )

                continue

            ocr_state = interpret_ocr_option_state(
                source_text=element.text,
                alias=matched_alias,
            )

            option_evidence = (
                ControlOptionEvidence(
                    value=option_value,
                    matched_alias=matched_alias,
                    source_text=element.text,
                    page_number=(
                        page.page_number
                    ),
                    ocr_state=ocr_state,
                    visual_state="not_checked",
                    label_similarity=similarity,
                    visual_confidence=0.0,
                )
            )

            evidence.append(
                option_evidence
            )

            matched_elements[
                str(option_value)
            ] = element

        if not evidence:
            return ControlFieldResult(
                field_name=field_name,
                value=None,
                status="field_not_found",
                confidence=0.0,
                method="unresolved",
                evidence=[],
                warnings=[
                    (
                        "The configured field did not "
                        "contain any valid options."
                    )
                ],
            )

        if all(
            item.ocr_state == "not_found"
            for item in evidence
        ):
            return ControlFieldResult(
                field_name=field_name,
                value=None,
                status="field_not_found",
                confidence=0.0,
                method="unresolved",
                evidence=evidence,
                warnings=[
                    (
                        "No configured option labels "
                        "were found."
                    )
                ],
            )

        ocr_result = resolve_from_ocr(
            field_name=field_name,
            option_evidence=evidence,
        )

        if ocr_result is not None:
            return ocr_result

        if use_visual_fallback:
            evidence = apply_visual_fallback(
                page=page,
                option_evidence=evidence,
                matched_elements=matched_elements,
            )

            visual_result = resolve_from_visual(
                field_name=field_name,
                option_evidence=evidence,
            )

            if visual_result is not None:
                return visual_result

        selected_count = sum(
            item.ocr_state == "selected"
            for item in evidence
        )

        warnings: list[str] = []

        if selected_count > 1:
            warnings.append(
                (
                    "Multiple options contained "
                    "selected OCR markers."
                )
            )

        elif selected_count == 0:
            warnings.append(
                (
                    "Control state could not be "
                    "resolved with sufficient confidence."
                )
            )

        else:
            warnings.append(
                (
                    "OCR identified one selected option, "
                    "but the complete group remained "
                    "internally inconsistent."
                )
            )

        return ControlFieldResult(
            field_name=field_name,
            value=None,
            status="requires_review",
            confidence=0.0,
            method="unresolved",
            evidence=evidence,
            warnings=warnings,
        )