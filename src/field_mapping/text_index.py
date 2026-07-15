from dataclasses import dataclass

from rapidfuzz import fuzz, process

from src.schemas import TextElement


@dataclass(frozen=True)
class TextMatch:
    """Result of matching an OCR element against a label."""

    element: TextElement
    similarity: float


class OCRTextIndex:
    """
    Searchable index over OCR text elements from one page.

    Supports:
        - exact and fuzzy label matching;
        - nearest element to the right;
        - nearest element below;
        - elements inside a vertical section.
    """

    def __init__(
        self,
        elements: list[TextElement],
    ) -> None:
        self.elements = sorted(
            elements,
            key=lambda element: (
                element.bounding_box.y1,
                element.bounding_box.x1,
            ),
        )

    @staticmethod
    def normalize_for_matching(value: str) -> str:
        """Normalize OCR text for label comparison."""

        return " ".join(
            value.lower()
            .replace(":", " ")
            .replace("-", " ")
            .split()
        )

    def find_best_label(
        self,
        labels: list[str],
        minimum_similarity: float = 80.0,
    ) -> TextMatch | None:
        """
        Find the OCR element that best matches one of the labels.
        """

        if not labels or not self.elements:
            return None

        normalized_labels = [
            self.normalize_for_matching(label)
            for label in labels
        ]

        best_match: TextMatch | None = None

        for element in self.elements:
            normalized_text = self.normalize_for_matching(
                element.text
            )

            result = process.extractOne(
                normalized_text,
                normalized_labels,
                scorer=fuzz.partial_ratio,
            )

            if result is None:
                continue

            _, similarity, _ = result

            if similarity < minimum_similarity:
                continue

            if (
                best_match is None
                or similarity > best_match.similarity
            ):
                best_match = TextMatch(
                    element=element,
                    similarity=float(similarity),
                )

        return best_match

    def find_containing_text(
        self,
        text: str,
    ) -> TextElement | None:
        """
        Find the first OCR element containing the requested text.
        """

        normalized_search = self.normalize_for_matching(text)

        for element in self.elements:
            normalized_element = self.normalize_for_matching(
                element.text
            )

            if normalized_search in normalized_element:
                return element

        return None

    def find_all_containing_text(
        self,
        text: str,
    ) -> list:
        """Find all elements containing the requested text."""

        normalized_search = self.normalize_for_matching(text)

        return [
            element
            for element in self.elements
            if normalized_search
            in self.normalize_for_matching(element.text)
        ]

    def nearest_right(
        self,
        anchor: TextElement,
        maximum_horizontal_gap: float = 600.0,
        vertical_tolerance: float = 25.0,
    ) -> TextElement | None:
        """
        Find the closest OCR element positioned to the right of
        an anchor and approximately on the same row.
        """

        anchor_box = anchor.bounding_box
        anchor_center_y = (
            anchor_box.y1 + anchor_box.y2
        ) / 2

        candidates: list[
            tuple[float, TextElement]
        ] = []

        for element in self.elements:
            if element is anchor:
                continue

            box = element.bounding_box
            element_center_y = (box.y1 + box.y2) / 2

            vertical_difference = abs(
                element_center_y - anchor_center_y
            )

            horizontal_gap = box.x1 - anchor_box.x2

            if horizontal_gap < -5:
                continue

            if horizontal_gap > maximum_horizontal_gap:
                continue

            if vertical_difference > vertical_tolerance:
                continue

            distance_score = (
                horizontal_gap
                + vertical_difference * 2
            )

            candidates.append(
                (distance_score, element)
            )

        if not candidates:
            return None

        candidates.sort(
            key=lambda candidate: candidate[0]
        )

        return candidates[0][1]

    def nearest_below(
        self,
        anchor: TextElement,
        maximum_vertical_gap: float = 80.0,
        horizontal_tolerance: float = 150.0,
    ) -> TextElement | None:
        """
        Find the closest OCR element below an anchor and within
        approximately the same horizontal region.
        """

        anchor_box = anchor.bounding_box

        candidates: list[
            tuple[float, TextElement]
        ] = []

        for element in self.elements:
            if element is anchor:
                continue

            box = element.bounding_box
            vertical_gap = box.y1 - anchor_box.y2

            if vertical_gap < -5:
                continue

            if vertical_gap > maximum_vertical_gap:
                continue

            horizontal_difference = abs(
                box.x1 - anchor_box.x1
            )

            if (
                horizontal_difference
                > horizontal_tolerance
            ):
                continue

            distance_score = (
                vertical_gap
                + horizontal_difference * 0.2
            )

            candidates.append(
                (distance_score, element)
            )

        if not candidates:
            return None

        candidates.sort(
            key=lambda candidate: candidate[0]
        )

        return candidates[0][1]

    def elements_between_y(
        self,
        start_y: float,
        end_y: float,
    ) -> list:
        """Return elements inside a vertical page interval."""

        return [
            element
            for element in self.elements
            if (
                element.bounding_box.y1 >= start_y
                and element.bounding_box.y2 <= end_y
            )
        ]
