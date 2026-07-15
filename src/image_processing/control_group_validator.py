from dataclasses import dataclass

from src.image_processing.control_detector import (
    ControlDetection,
)


@dataclass(frozen=True)
class ControlGroupResult:
    selected_option: str | None
    status: str
    confidence: float
    detections: dict[str, ControlDetection]


def resolve_single_choice_group(
    detections: dict[str, ControlDetection],
) -> ControlGroupResult:
    """
    Resolve a mutually exclusive radio-button group.

    Exactly one option must be selected. Otherwise, the group is
    reported as ambiguous instead of inventing a value.
    """

    selected_options = [
        option_name
        for option_name, detection
        in detections.items()
        if detection.state == "selected"
    ]

    if len(selected_options) == 1:
        selected_option = selected_options[0]

        return ControlGroupResult(
            selected_option=selected_option,
            status="resolved",
            confidence=(
                detections[
                    selected_option
                ].confidence
            ),
            detections=detections,
        )

    if len(selected_options) > 1:
        return ControlGroupResult(
            selected_option=None,
            status="multiple_selected",
            confidence=0.0,
            detections=detections,
        )

    unresolved_states = {
        detection.state
        for detection in detections.values()
    }

    if (
        "uncertain" in unresolved_states
        or "not_found" in unresolved_states
    ):
        status = "insufficient_visual_evidence"
    else:
        status = "none_selected"

    return ControlGroupResult(
        selected_option=None,
        status=status,
        confidence=0.0,
        detections=detections,
    )