from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from src.schemas import BoundingBox


ControlState = Literal[
    "selected",
    "unselected",
    "uncertain",
    "not_found",
]


@dataclass(frozen=True)
class ControlDetection:
    """Result of detecting one checkbox or radio button."""

    state: ControlState
    confidence: float
    bounding_box: BoundingBox | None
    fill_ratio: float | None
    shape: Literal[
        "square",
        "circle",
        "unknown",
    ] | None


def load_grayscale_image(
    image_path: str | Path,
) -> np.ndarray:
    """Load an image as grayscale with Windows-path support."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image_bytes = np.fromfile(
        str(image_path),
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise ValueError(
            f"OpenCV could not read image: {image_path}"
        )

    return image


def calculate_circularity(
    contour: np.ndarray,
) -> float:
    """Calculate contour circularity."""

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(
        contour,
        closed=True,
    )

    if perimeter <= 0:
        return 0.0

    return float(
        4.0
        * np.pi
        * area
        / (perimeter * perimeter)
    )


def calculate_inner_fill_ratio(
    binary_image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
) -> float:
    """
    Calculate foreground ink only in the central core of a control.

    Approximately 32% is removed from every side. This excludes the
    checkbox/radio outline and measures only the internal mark.
    """

    horizontal_margin = max(
        2,
        int(width * 0.32),
    )

    vertical_margin = max(
        2,
        int(height * 0.32),
    )

    inner_x1 = x + horizontal_margin
    inner_y1 = y + vertical_margin
    inner_x2 = x + width - horizontal_margin
    inner_y2 = y + height - vertical_margin

    if (
        inner_x2 <= inner_x1
        or inner_y2 <= inner_y1
    ):
        return 0.0

    inner_region = binary_image[
        inner_y1:inner_y2,
        inner_x1:inner_x2,
    ]

    if inner_region.size == 0:
        return 0.0

    foreground_pixels = cv2.countNonZero(
        inner_region
    )

    return float(
        foreground_pixels
        / inner_region.size
    )


def classify_control_state(
    fill_ratio: float,
) -> tuple[ControlState, float]:
    """
    Classify a control using central-core ink density.

    A wide uncertain interval is deliberately used so ambiguous
    controls do not become incorrect Boolean values.
    """

    if fill_ratio >= 0.55:
        confidence = min(
            1.0,
            0.70 + (
                fill_ratio - 0.55
            ),
        )

        return "selected", round(
            confidence,
            4,
        )

    if fill_ratio <= 0.15:
        confidence = min(
            1.0,
            0.80 + (
                0.15 - fill_ratio
            ),
        )

        return "unselected", round(
            confidence,
            4,
        )

    return "uncertain", 0.50


def detect_control_near_label(
    image: np.ndarray,
    label_box: BoundingBox,
    search_left: int = 55,
    search_inside: int = 45,
    vertical_padding: int = 10,
) -> ControlDetection:
    """
    Detect a checkbox or radio control close to an OCR option label.

    The detector searches both immediately before the text and inside
    the beginning of the OCR bounding box because PaddleOCR often
    includes the control in the same text polygon.

    No interpretation of OCR symbols is performed here.
    """

    if image is None or image.size == 0:
        raise ValueError(
            "Cannot detect controls in an empty image."
        )

    image_height, image_width = image.shape[:2]

    label_height = max(
        1,
        int(label_box.y2 - label_box.y1),
    )

    search_x1 = max(
        0,
        int(label_box.x1) - search_left,
    )

    search_x2 = min(
        image_width,
        int(label_box.x1) + search_inside,
    )

    search_y1 = max(
        0,
        int(label_box.y1) - vertical_padding,
    )

    search_y2 = min(
        image_height,
        int(label_box.y2) + vertical_padding,
    )

    search_region = image[
        search_y1:search_y2,
        search_x1:search_x2,
    ]

    if search_region.size == 0:
        return ControlDetection(
            state="not_found",
            confidence=0.0,
            bounding_box=None,
            fill_ratio=None,
            shape=None,
        )

    blurred = cv2.GaussianBlur(
        search_region,
        (3, 3),
        0,
    )

    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        8,
    )

    # Connect tiny breaks in the control outline.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2),
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    minimum_size = max(
        8,
        int(label_height * 0.28),
    )

    maximum_size = max(
        minimum_size + 2,
        int(label_height * 1.45),
    )

    label_center_y = (
        label_box.y1 + label_box.y2
    ) / 2

    candidates: list[
        tuple[
            float,
            int,
            int,
            int,
            int,
            Literal[
                "square",
                "circle",
                "unknown",
            ],
            float,
        ]
    ] = []

    for contour in contours:
        x, y, width, height = cv2.boundingRect(
            contour
        )
        if min(width, height) < 8:
            continue

        if not (
            minimum_size <= width <= maximum_size
            and minimum_size <= height <= maximum_size
        ):
            continue

        aspect_ratio = width / float(height)

        if not 0.55 <= aspect_ratio <= 1.45:
            continue

        absolute_x = search_x1 + x
        absolute_y = search_y1 + y

        control_center_x = (
            absolute_x + width / 2
        )

        control_center_y = (
            absolute_y + height / 2
        )

        vertical_distance = abs(
            control_center_y - label_center_y
        )

        # A control should be near the beginning of the OCR label.
        horizontal_distance = abs(
            control_center_x
            - label_box.x1
        )

        if vertical_distance > max(
            16,
            label_height * 0.75,
        ):
            continue

        if horizontal_distance > search_left:
            continue

        contour_area = cv2.contourArea(
            contour
        )

        if contour_area <= 1:
            continue

        rectangle_area = width * height
        extent = contour_area / rectangle_area

        circularity = calculate_circularity(
            contour
        )

        if circularity >= 0.55:
            shape = "circle"

        elif extent >= 0.30:
            shape = "square"

        else:
            continue

        fill_ratio = calculate_inner_fill_ratio(
            binary_image=binary,
            x=x,
            y=y,
            width=width,
            height=height,
        )

        # Prefer candidates vertically aligned with the text and
        # closest to the label start.
        candidate_score = (
            vertical_distance * 3
            + horizontal_distance
        )

        # Penalize shapes that are less likely to be form controls.
        if shape == "unknown":
            candidate_score += 25

        candidates.append(
            (
                candidate_score,
                absolute_x,
                absolute_y,
                width,
                height,
                shape,
                fill_ratio,
            )
        )

    if not candidates:
        return ControlDetection(
            state="not_found",
            confidence=0.0,
            bounding_box=None,
            fill_ratio=None,
            shape=None,
        )

    candidates.sort(
        key=lambda candidate: candidate[0]
    )

    (
        _,
        control_x,
        control_y,
        control_width,
        control_height,
        shape,
        fill_ratio,
    ) = candidates[0]

    state, confidence = classify_control_state(
        fill_ratio
    )

    return ControlDetection(
        state=state,
        confidence=round(
            confidence,
            4,
        ),
        bounding_box=BoundingBox(
            x1=float(control_x),
            y1=float(control_y),
            x2=float(
                control_x + control_width
            ),
            y2=float(
                control_y + control_height
            ),
        ),
        fill_ratio=round(
            fill_ratio,
            4,
        ),
        shape=shape,
    )


def draw_control_detection(
    image: np.ndarray,
    detection: ControlDetection,
    label: str,
) -> np.ndarray:
    """Draw one control-detection result for debugging."""

    annotated_image = image.copy()

    if detection.bounding_box is None:
        return annotated_image

    if len(annotated_image.shape) == 2:
        annotated_image = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_GRAY2BGR,
        )

    colours = {
        "selected": (0, 180, 0),
        "unselected": (255, 120, 0),
        "uncertain": (0, 165, 255),
        "not_found": (0, 0, 255),
    }

    colour = colours[detection.state]

    box = detection.bounding_box

    point_one = (
        int(box.x1),
        int(box.y1),
    )

    point_two = (
        int(box.x2),
        int(box.y2),
    )

    cv2.rectangle(
        annotated_image,
        point_one,
        point_two,
        colour,
        2,
    )

    annotation = (
        f"{label}: {detection.state} "
        f"fill={detection.fill_ratio}"
    )

    cv2.putText(
        annotated_image,
        annotation,
        (
            int(box.x1),
            max(15, int(box.y1) - 6),
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        colour,
        1,
        cv2.LINE_AA,
    )

    return annotated_image