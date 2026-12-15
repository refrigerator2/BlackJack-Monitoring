"""Card localization (isolated & shingled stacks) and face-down classification."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.models import CardDetection, CardStatus, ZoneConfig

#: Minimum contour area (px) considered a card candidate; anything smaller is
#: treated as segmentation noise.
_MIN_CARD_AREA_PX: int = 500

#: Cards whose mask area is at least this fraction of the largest card in the
#: zone are treated as isolated (not part of a shingled stack).
_ISOLATED_AREA_RATIO: float = 0.55

#: Isolated cards whose contour area deviates from the median by more than
#: this fraction are treated as outliers and discarded.
_OUTLIER_AREA_DEVIATION: float = 0.55


class CardDetector:
    """Detects isolated and overlapping cards within a zone mask."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def detect_in_zone(
        self,
        warped_bgr: np.ndarray,
        zone_mask: np.ndarray,
        zone: ZoneConfig,
    ) -> list[CardDetection]:
        """Locate cards and visible corner indices inside a single table zone."""
        detections: list[CardDetection] = []
        if zone_mask is None or zone_mask.size == 0:
            return detections

        # `zone_mask` is cropped to `zone.rect`: shape (y2 - y1, x2 - x1).
        # All geometry is computed in zone-crop space, then translated to
        # canonical 1280x720 canvas coordinates.
        zone_left_x, zone_top_y = int(zone.rect[0]), int(zone.rect[1])

        contours, _ = cv2.findContours(
            zone_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        card_contours = [
            contour for contour in contours if cv2.contourArea(contour) >= _MIN_CARD_AREA_PX
        ]
        if not card_contours:
            return detections

        contour_areas = np.array(
            [cv2.contourArea(contour) for contour in card_contours], dtype=np.float64
        )
        median_area = float(np.median(contour_areas))
        max_area = float(np.max(contour_areas))

        for contour, area in zip(card_contours, contour_areas):
            # Reject tiny fragments and drastically smaller noise blobs.
            if area < median_area * _OUTLIER_AREA_DEVIATION:
                continue
            # Shingled stacks produce merged contours far larger than a single
            # card; M2 only handles isolated cards, so skip them for now.
            if max_area > area and area < max_area * _ISOLATED_AREA_RATIO:
                continue

            detections.append(
                self._isolated_detection(contour, zone_left_x, zone_top_y, zone)
            )

        return detections

    def _isolated_detection(
        self,
        contour: np.ndarray,
        zone_left_x: int,
        zone_top_y: int,
        zone: ZoneConfig,
    ) -> CardDetection:
        """Build a canvas-space CardDetection for one isolated card contour."""
        rotated_rect = cv2.minAreaRect(contour)
        (center_x, center_y), (rect_width, rect_height), raw_angle = rotated_rect
        box_corners_local = cv2.boxPoints(rotated_rect)

        centroid = (float(center_x) + zone_left_x, float(center_y) + zone_top_y)
        box_corners_canvas = box_corners_local + np.array(
            [zone_left_x, zone_top_y], dtype=np.float64
        )
        bbox = self._bbox_from_points(box_corners_canvas)
        angle_deg = self._normalize_angle(raw_angle, rect_width, rect_height)
        corner_point = self._top_left_corner(box_corners_canvas)

        return CardDetection(
            zone_id=zone.zone_id,
            centroid=centroid,
            bbox=bbox,
            angle_deg=angle_deg,
            status=CardStatus.FACE_UP,
            rank=None,
            confidence=0.0,
            corner_point=corner_point,
            cluster_id=0,
        )

    @staticmethod
    def _bbox_from_points(points: np.ndarray) -> tuple[int, int, int, int]:
        """Return the int (x1, y1, x2, y2) bbox of a set of (x, y) points."""
        x_coords, y_coords = points[:, 0], points[:, 1]
        x1 = max(int(np.floor(x_coords.min())), 0)
        y1 = max(int(np.floor(y_coords.min())), 0)
        x2 = int(np.ceil(x_coords.max()))
        y2 = int(np.ceil(y_coords.max()))
        return (x1, y1, x2, y2)

    @staticmethod
    def _normalize_angle(angle: float, rect_w: float, rect_h: float) -> float:
        """Normalize minAreaRect angle to the card's long-axis orientation.

        Returns the rotation (deg, counter-clockwise) of the card's long axis
        relative to the horizontal image axis, in (-90, 90].
        """
        if rect_w < rect_h:
            angle -= 90.0
        angle = ((angle + 90.0) % 180.0) - 90.0
        return float(angle)

    @staticmethod
    def _top_left_corner(points: np.ndarray) -> tuple[float, float]:
        """Return the top-most then left-most box corner (canvas coordinates)."""
        order = np.lexsort((points[:, 0], points[:, 1]))
        top_left = points[order[0]]
        return (float(top_left[0]), float(top_left[1]))

    def is_face_down(self, card_patch_bgr: np.ndarray) -> bool:
        """Classify whether a localized card patch is face-down using border/interior stats."""
        raise NotImplementedError("TODO: Milestone M3")
