"""Milestone M2 & M3 tests: isolated cards, face-down classification, and shingled stacks.

All tests operate on synthetic canonical 1280x720 BGR frames and cropped zone
masks matching `TableSegmenter.extract_zone_mask()` output.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import build_default_zones
from src.card_detector import CardDetector
from src.models import CANONICAL_CANVAS_SIZE, CardDetection, CardStatus, ZoneConfig, load_config
from src.segmentation import TableSegmenter

CONFIG_PATH = REPO_ROOT / "configs" / "default_config.yaml"
CARD_W, CARD_H = 90, 130  # Realistic card size on 1280x720 canonical canvas


def make_empty_canvas() -> tuple[np.ndarray, np.ndarray]:
    """Return a clean green-felt canonical canvas (720, 1280, 3) and empty mask."""
    w, h = CANONICAL_CANVAS_SIZE
    frame = np.full((h, w, 3), (40, 130, 60), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    return frame, mask


def make_face_up_card_patch(rank: str = "A", w: int = CARD_W, h: int = CARD_H) -> np.ndarray:
    """Create a bright white-bordered face-up card patch (BGR)."""
    card = np.full((h, w, 3), (242, 242, 242), dtype=np.uint8)
    cv2.rectangle(card, (1, 1), (w - 2, h - 2), (210, 210, 210), 1)
    # Top-left and bottom-right corner rank indices.
    cv2.putText(card, rank, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(card, rank, (w - 26, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    # Simple center pip.
    cv2.circle(card, (w // 2, h // 2), 14, (30, 30, 200), -1)
    return card


def make_face_down_card_patch(w: int = CARD_W, h: int = CARD_H) -> np.ndarray:
    """Create a high-saturation textured card-back patch (BGR)."""
    card = np.full((h, w, 3), (150, 35, 30), dtype=np.uint8)  # rich blue back
    # Repeating cross-hatch texture across the entire back (no white border).
    for y in range(0, h, 8):
        cv2.line(card, (0, y), (w - 1, y), (190, 60, 40), 1)
    for x in range(0, w, 8):
        cv2.line(card, (x, 0), (x, h - 1), (110, 20, 20), 1)
    cv2.rectangle(card, (8, 8), (w - 9, h - 9), (200, 90, 50), 2)
    return card


def paste_rotated_card(
    frame: np.ndarray,
    mask: np.ndarray,
    card_bgr: np.ndarray,
    center: tuple[float, float],
    angle_deg: float = 0.0,
) -> tuple[float, float]:
    """Composite `card_bgr` onto `frame` and `mask` at `center` rotated by `angle_deg`.

    Returns the canvas (x, y) coordinates of the card's top-left corner after rotation.
    """
    ch, cw = card_bgr.shape[:2]
    H, W = frame.shape[:2]
    cx, cy = center

    # Place card in a padded canvas-sized buffer via warpAffine.
    mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle_deg, 1.0)
    mat[0, 2] += cx - cw / 2.0
    mat[1, 2] += cy - ch / 2.0

    warped_card = cv2.warpAffine(card_bgr, mat, (W, H), flags=cv2.INTER_LINEAR)
    card_alpha = np.full((ch, cw), 255, dtype=np.uint8)
    warped_alpha = cv2.warpAffine(card_alpha, mat, (W, H), flags=cv2.INTER_NEAREST)

    fg = warped_alpha > 0
    frame[fg] = warped_card[fg]
    mask[fg] = 255

    tl = mat @ np.array([0.0, 0.0, 1.0])
    return float(tl[0]), float(tl[1])


def point_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class TestCardDetectorM2Isolated(unittest.TestCase):
    """M2 tests: isolated card detection, coordinates, and rotation handling."""

    def setUp(self) -> None:
        cfg = load_config(CONFIG_PATH)
        self.detector = CardDetector(dict(cfg["card_detector"]))
        self.segmenter = TableSegmenter(dict(cfg["segmentation"]))
        zones = build_default_zones(*CANONICAL_CANVAS_SIZE, num_players=3)
        self.p1_zone: ZoneConfig = next(z for z in zones if z.zone_id == "P1")
        self.dealer_zone: ZoneConfig = next(z for z in zones if z.zone_id == "DEALER")

    def _zone_center(self, zone: ZoneConfig) -> tuple[float, float]:
        x1, y1, x2, y2 = zone.rect
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def test_empty_zone_returns_empty_list(self) -> None:
        frame, mask = make_empty_canvas()
        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)
        self.assertEqual(dets, [])

    def test_detect_single_upright_card(self) -> None:
        frame, mask = make_empty_canvas()
        cx, cy = self._zone_center(self.p1_zone)
        paste_rotated_card(frame, mask, make_face_up_card_patch("K"), (cx, cy), angle_deg=0.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)

        self.assertEqual(len(dets), 1)
        det: CardDetection = dets[0]
        self.assertEqual(det.zone_id, "P1")
        self.assertEqual(det.status, CardStatus.FACE_UP)
        self.assertLess(point_dist(det.centroid, (cx, cy)), 15.0)

        # Coordinates must be in canonical canvas space inside P1.rect.
        zx1, zy1, zx2, zy2 = self.p1_zone.rect
        bx1, by1, bx2, by2 = det.bbox
        self.assertGreaterEqual(bx1, zx1 - 2)
        self.assertGreaterEqual(by1, zy1 - 2)
        self.assertLessEqual(bx2, zx2 + 2)
        self.assertLessEqual(by2, zy2 + 2)
        self.assertIsNotNone(det.corner_point)

    def test_detect_rotated_card(self) -> None:
        frame, mask = make_empty_canvas()
        cx, cy = self._zone_center(self.p1_zone)
        paste_rotated_card(frame, mask, make_face_up_card_patch("7"), (cx, cy), angle_deg=35.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)

        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].status, CardStatus.FACE_UP)
        self.assertLess(point_dist(dets[0].centroid, (cx, cy)), 15.0)

    def test_detect_multiple_isolated_cards(self) -> None:
        frame, mask = make_empty_canvas()
        x1, y1, x2, y2 = self.p1_zone.rect
        cy = (y1 + y2) / 2.0
        c1 = (x1 + (x2 - x1) * 0.28, cy)
        c2 = (x1 + (x2 - x1) * 0.72, cy)
        paste_rotated_card(frame, mask, make_face_up_card_patch("A"), c1, angle_deg=-10.0)
        paste_rotated_card(frame, mask, make_face_up_card_patch("9"), c2, angle_deg=12.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)

        self.assertEqual(len(dets), 2)
        for target in (c1, c2):
            nearest = min(point_dist(d.centroid, target) for d in dets)
            self.assertLess(nearest, 20.0)


class TestCardDetectorM3FaceDownAndShingled(unittest.TestCase):
    """M3 tests: face-down classification and shingled/overlapping stack localization."""

    def setUp(self) -> None:
        cfg = load_config(CONFIG_PATH)
        self.detector = CardDetector(dict(cfg["card_detector"]))
        self.segmenter = TableSegmenter(dict(cfg["segmentation"]))
        zones = build_default_zones(*CANONICAL_CANVAS_SIZE, num_players=3)
        self.p1_zone: ZoneConfig = next(z for z in zones if z.zone_id == "P1")
        self.dealer_zone: ZoneConfig = next(z for z in zones if z.zone_id == "DEALER")

    def test_is_face_down_unit(self) -> None:
        face_up = make_face_up_card_patch("Q")
        face_down = make_face_down_card_patch()
        self.assertFalse(self.detector.is_face_down(face_up))
        self.assertTrue(self.detector.is_face_down(face_down))

    def test_detect_in_zone_labels_face_down_card(self) -> None:
        frame, mask = make_empty_canvas()
        x1, y1, x2, y2 = self.dealer_zone.rect
        center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        paste_rotated_card(frame, mask, make_face_down_card_patch(), center, angle_deg=0.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.dealer_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.dealer_zone)

        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].zone_id, "DEALER")
        self.assertEqual(dets[0].status, CardStatus.FACE_DOWN)
        self.assertIsNone(dets[0].rank)

    def test_detect_mixed_face_up_and_face_down_in_dealer_zone(self) -> None:
        frame, mask = make_empty_canvas()
        x1, y1, x2, y2 = self.dealer_zone.rect
        cy = (y1 + y2) / 2.0
        paste_rotated_card(frame, mask, make_face_up_card_patch("10"), (x1 + 120.0, cy), 0.0)
        paste_rotated_card(frame, mask, make_face_down_card_patch(), (x1 + 270.0, cy), 0.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.dealer_zone)
        dets = self.detector.detect_in_zone(frame, zone_mask, self.dealer_zone)

        self.assertEqual(len(dets), 2)
        self.assertEqual({d.status for d in dets}, {CardStatus.FACE_UP, CardStatus.FACE_DOWN})

    def test_detect_shingled_two_card_stack(self) -> None:
        frame, mask = make_empty_canvas()
        x1, y1, x2, y2 = self.p1_zone.rect
        base = (x1 + 110.0, y1 + 100.0)
        # Diagonal cascade: both top-left corners remain exposed inside one merged contour.
        paste_rotated_card(frame, mask, make_face_up_card_patch("8"), base, 0.0)
        paste_rotated_card(frame, mask, make_face_up_card_patch("5"), (base[0] + 38.0, base[1] + 24.0), 0.0)

        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        # Sanity check: the two cards actually form a single connected component.
        num_labels, _ = cv2.connectedComponents(zone_mask)
        self.assertEqual(num_labels - 1, 1)

        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)
        self.assertEqual(len(dets), 2)
        self.assertTrue(all(d.status == CardStatus.FACE_UP for d in dets))
        # Detections must refer to two distinct card positions/corners.
        pts = [d.corner_point or d.centroid for d in dets]
        self.assertGreaterEqual(point_dist(pts[0], pts[1]), 20.0)

    def test_detect_shingled_three_card_stack(self) -> None:
        frame, mask = make_empty_canvas()
        x1, y1, x2, y2 = self.p1_zone.rect
        base = (x1 + 95.0, y1 + 95.0)
        for idx, rank in enumerate(("4", "6", "9")):
            paste_rotated_card(
                frame,
                mask,
                make_face_up_card_patch(rank),
                (base[0] + idx * 36.0, base[1] + idx * 22.0),
                0.0,
            )

        zone_mask = self.segmenter.extract_zone_mask(mask, self.p1_zone)
        num_labels, _ = cv2.connectedComponents(zone_mask)
        self.assertEqual(num_labels - 1, 1)

        dets = self.detector.detect_in_zone(frame, zone_mask, self.p1_zone)
        self.assertEqual(len(dets), 3)
        self.assertTrue(all(d.status == CardStatus.FACE_UP for d in dets))


if __name__ == "__main__":
    unittest.main()
