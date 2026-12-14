"""Milestone M1 tests: video I/O, homography calibration, and segmentation.

All tests use synthetic data (temp .mp4 files, generated frames) — no webcam,
GUI, or external assets required.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import calibrate_table  # noqa: E402  (script module, imported after path fix)

from src.calibration import build_default_zones, compute_homography, warp_table
from src.models import CANONICAL_CANVAS_SIZE, TableCalibration, ZoneConfig, load_config
from src.segmentation import TableSegmenter
from src.video_source import VideoSource

CONFIG_PATH = REPO_ROOT / "configs" / "default_config.yaml"


def make_test_video(path: Path, n_frames: int = 10, size: tuple[int, int] = (160, 120), fps: int = 25) -> None:
    """Write a small synthetic .mp4 with cv2.VideoWriter."""
    width, height = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():  # pragma: no cover - codec fallback
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened(), "could not open VideoWriter for test video"
    rng = np.random.default_rng(42)
    for i in range(n_frames):
        frame = np.full((height, width, 3), (30 + i, 120, 50), dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (40, 40), (240, 240, 240), -1)
        writer.write(frame)
    writer.release()


class TestVideoSource(unittest.TestCase):
    """VideoSource over temp .mp4 files and source-string resolution."""

    def test_read_temp_mp4_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "synthetic.mp4"
            make_test_video(video_path, n_frames=10)

            with VideoSource(str(video_path), target_fps=30) as source:
                self.assertEqual(source.frame_size, (160, 120))
                self.assertAlmostEqual(source.fps, 25.0, delta=2.0)

                n_read = 0
                while True:
                    ok, frame = source.read()
                    if not ok:
                        break
                    self.assertIsInstance(frame, np.ndarray)
                    self.assertEqual(frame.dtype, np.uint8)
                    self.assertEqual(frame.shape, (120, 160, 3))
                    n_read += 1
                self.assertEqual(n_read, 10)

                # Exhausted source keeps returning (False, None).
                ok, frame = source.read()
                self.assertFalse(ok)
                self.assertIsNone(frame)

    def test_release_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "synthetic.mp4"
            make_test_video(video_path, n_frames=3)
            source = VideoSource(str(video_path))
            source.release()
            source.release()  # must not raise

    def test_missing_file_raises_runtime_error(self) -> None:
        missing = "/nonexistent/path/missing_video.mp4"
        with self.assertRaises(RuntimeError):
            VideoSource(missing).read()
        with self.assertRaises(RuntimeError):
            with VideoSource(missing):
                pass

    def test_source_resolution(self) -> None:
        # Camera indices: int or digit string.
        self.assertEqual(VideoSource(0)._resolve_source(), 0)
        self.assertEqual(VideoSource("1")._resolve_source(), 1)
        # Paths and URLs pass through unchanged.
        self.assertEqual(VideoSource("data/table.mp4")._resolve_source(), "data/table.mp4")
        url = "http://192.168.1.42:4747/video"
        self.assertEqual(VideoSource(url)._resolve_source(), url)


class TestCalibration(unittest.TestCase):
    """compute_homography / warp_table round-trip and zone layout."""

    def _make_quad_table(
        self, size: tuple[int, int] = (640, 480)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Synthetic frame with a green felt quadrilateral on a dark surround."""
        w, h = size
        frame = np.full((h, w, 3), (20, 25, 30), dtype=np.uint8)  # dark room
        quad = np.array([[80, 60], [560, 70], [600, 430], [40, 420]], dtype=np.float32)
        cv2.fillPoly(frame, [quad.astype(np.int32)], (45, 125, 55))  # green felt
        cv2.rectangle(frame, (250, 200), (330, 280), (240, 240, 240), -1)  # white card
        return frame, quad

    def test_compute_homography_maps_corners(self) -> None:
        src = [(10.0, 20.0), (300.0, 15.0), (320.0, 250.0), (5.0, 240.0)]
        H = compute_homography(src, CANONICAL_CANVAS_SIZE)
        self.assertEqual(H.shape, (3, 3))
        self.assertEqual(H.dtype, np.float64)

        dst_expected = np.array(
            [[0, 0], [1279, 0], [1279, 719], [0, 719]], dtype=np.float64
        )
        for s, d in zip(src, dst_expected):
            p = H @ np.array([s[0], s[1], 1.0])
            p /= p[2]
            self.assertTrue(np.allclose(p[:2], d, atol=1e-6), f"{s} -> {p[:2]}, expected {d}")

    def test_compute_homography_validation(self) -> None:
        with self.assertRaises(ValueError):
            compute_homography([(0.0, 0.0), (1.0, 1.0)])  # only 2 corners
        with self.assertRaises(ValueError):
            compute_homography([(0.0, 0.0), (np.nan, 1.0), (2.0, 2.0), (3.0, 3.0)])

    def test_warp_table_round_trip(self) -> None:
        frame, quad = self._make_quad_table()
        W, Hc = CANONICAL_CANVAS_SIZE
        homography = compute_homography(
            [(float(x), float(y)) for x, y in quad], (W, Hc)
        )
        zones = build_default_zones(W, Hc, num_players=3)
        calibration = TableCalibration(
            canvas_width=W,
            canvas_height=Hc,
            src_corners=[(float(x), float(y)) for x, y in quad],
            homography=[[float(v) for v in row] for row in homography],
            zones=zones,
        )

        warped = warp_table(frame, calibration)
        self.assertEqual(warped.shape, (Hc, W, 3))
        self.assertEqual(warped.dtype, np.uint8)

        # The felt quad should now fill (almost) the whole canvas: sample
        # points near the canvas corners must be green felt, not dark room.
        for cx, cy in [(30, 30), (W - 30, 30), (W - 30, Hc - 30), (30, Hc - 30)]:
            b, g, r = warped[cy, cx]
            self.assertGreater(g, b + 20, f"expected felt at ({cx}, {cy}), got {(b, g, r)}")

    def test_build_default_zones_layout(self) -> None:
        W, H = CANONICAL_CANVAS_SIZE
        zones = build_default_zones(W, H, num_players=3)
        self.assertEqual(len(zones), 4)
        self.assertEqual(zones[0].zone_id, "DEALER")
        self.assertEqual(zones[0].role, "dealer")

        dealer = zones[0]
        for zone in zones[1:]:
            self.assertEqual(zone.role, "player")
            # Dealer sits above every player zone.
            self.assertLess(dealer.rect[3], zone.rect[1])

        # Player zones are evenly spread left-to-right and non-overlapping.
        players = zones[1:]
        self.assertEqual([z.zone_id for z in players], ["P1", "P2", "P3"])
        for left, right in zip(players, players[1:]):
            self.assertLessEqual(left.rect[2], right.rect[0])

        # All zones inside the canvas with positive area.
        for zone in zones:
            x1, y1, x2, y2 = zone.rect
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, W)
            self.assertLessEqual(y2, H)
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)

    def test_build_default_zones_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_default_zones(num_players=2)

    def test_calibration_json_round_trip(self) -> None:
        W, H = CANONICAL_CANVAS_SIZE
        src_corners = [(10.0, 20.0), (630.0, 18.0), (640.0, 470.0), (15.0, 460.0)]
        homography = compute_homography(src_corners, (W, H))
        calibration = TableCalibration(
            canvas_width=W,
            canvas_height=H,
            src_corners=src_corners,
            homography=[[float(v) for v in row] for row in homography],
            zones=build_default_zones(W, H, num_players=4),
            green_bgr_mean=[42.5, 118.0, 35.2],
            hsv_green_lower=[35, 40, 40],
            hsv_green_upper=[90, 255, 255],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "calibration.json"
            calibration.save_json(out_path)
            loaded = TableCalibration.load_json(out_path)

        self.assertEqual(loaded, calibration)
        self.assertEqual(len(loaded.zones), 5)  # DEALER + P1..P4


class TestTableSegmenter(unittest.TestCase):
    """Background calibration and foreground segmentation on synthetic frames."""

    def setUp(self) -> None:
        cfg = load_config(CONFIG_PATH)
        self.config = dict(cfg["segmentation"])
        self.segmenter = TableSegmenter(self.config)

    def _make_table_frame(
        self,
        size: tuple[int, int] = (720, 1280),
        card_rect: tuple[int, int, int, int] | None = (400, 430, 520, 580),
        seed: int = 7,
    ) -> np.ndarray:
        """Noisy green felt with an optional white card and tiny noise blobs."""
        h, w = size
        rng = np.random.default_rng(seed)
        felt = np.array([40, 130, 60], dtype=np.float64)  # BGR green felt
        frame = np.clip(
            felt[None, None, :] + rng.normal(0.0, 6.0, (h, w, 3)), 0, 255
        ).astype(np.uint8)
        if card_rect is not None:
            x1, y1, x2, y2 = card_rect
            cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 240, 245), -1)
        # Tiny colored noise blobs (chips/dust specks) that must be filtered.
        for _ in range(12):
            nx, ny = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
            color = (0, 0, 255) if rng.random() < 0.5 else (255, 0, 0)
            cv2.circle(frame, (nx, ny), 2, color, -1)
        return frame

    def test_calibrate_background_stats(self) -> None:
        frame = self._make_table_frame(card_rect=None)
        self.segmenter.calibrate_background(frame)

        self.assertIsNotNone(self.segmenter.green_bgr_mean)
        mean = np.asarray(self.segmenter.green_bgr_mean)
        self.assertTrue(np.allclose(mean, [40, 130, 60], atol=6.0))
        # Adaptive HSV bounds must bracket the felt hue and be valid.
        lo = np.asarray(self.segmenter.hsv_green_lower)
        hi = np.asarray(self.segmenter.hsv_green_upper)
        self.assertTrue(np.all(lo <= hi))
        self.assertTrue(np.all((lo >= 0) & (hi <= 255)))
        felt_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        felt_hue_median = float(np.median(felt_hsv[:, :, 0]))
        self.assertTrue(int(lo[0]) <= felt_hue_median <= int(hi[0]))

    def test_segment_foreground_separates_card(self) -> None:
        empty = self._make_table_frame(card_rect=None, seed=7)
        # Different seed than `empty` so the test exercises real noisy frames
        # (identical noise would make background subtraction trivially perfect).
        with_card = self._make_table_frame(card_rect=(400, 430, 520, 580), seed=8)
        self.segmenter.calibrate_background(empty)
        mask = self.segmenter.segment_foreground(with_card)

        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, with_card.shape[:2])
        unique = set(np.unique(mask))
        self.assertTrue(unique.issubset({0, 255}))

        # The whole card interior must be foreground.
        x1, y1, x2, y2 = (400, 430, 520, 580)
        card_mask = mask[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5]
        self.assertGreater(float((card_mask == 255).mean()), 0.95)

    def test_segment_foreground_filters_small_blobs(self) -> None:
        empty = self._make_table_frame(card_rect=None, seed=7)
        noisy = self._make_table_frame(card_rect=None, seed=7)
        self.segmenter.calibrate_background(empty)
        mask = self.segmenter.segment_foreground(noisy)

        # Only tiny noise blobs exist; everything must be filtered out.
        self.assertEqual(int((mask == 255).sum()), 0)

        # A card-sized blob survives, confirming the filter is size-based.
        with_card = self._make_table_frame(card_rect=(100, 100, 220, 200), seed=7)
        mask2 = self.segmenter.segment_foreground(with_card)
        self.assertGreater(int((mask2 == 255).sum()), 1000)

    def test_extract_zone_mask(self) -> None:
        W, H = CANONICAL_CANVAS_SIZE
        zones = build_default_zones(W, H, num_players=3)
        player_zone = next(z for z in zones if z.zone_id == "P1")

        # Full-canvas mask with a card drawn inside the P1 zone.
        fg = np.zeros((H, W), dtype=np.uint8)
        x1, y1, x2, y2 = player_zone.rect
        card = (x1 + 20, y1 + 20, x1 + 90, y1 + 120)
        cv2.rectangle(fg, (card[0], card[1]), (card[2], card[3]), 255, -1)
        # A blob outside the zone must not leak into the extracted mask.
        cv2.rectangle(fg, (5, 5), (30, 30), 255, -1)

        zone_mask = self.segmenter.extract_zone_mask(fg, player_zone)

        # Documented behavior: cropped to zone.rect.
        self.assertEqual(zone_mask.shape, (y2 - y1, x2 - x1))
        self.assertEqual(zone_mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(zone_mask)).issubset({0, 255}))
        self.assertGreater(int((zone_mask == 255).sum()), 0)
        # The out-of-zone blob at (5, 5) is not present in the cropped mask.
        self.assertEqual(int(zone_mask[0, 0]), 0)


class TestCalibrateScript(unittest.TestCase):
    """Smoke tests for scripts/calibrate_table.py CLI plumbing."""

    def test_parse_args_defaults(self) -> None:
        with mock.patch.object(sys, "argv", ["calibrate_table.py", "--source", "0"]):
            args = calibrate_table.parse_args()
        self.assertEqual(args.source, "0")
        self.assertEqual(args.output, "configs/calibration.json")
        self.assertEqual(args.players, 3)

    def test_parse_args_custom_values(self) -> None:
        argv = [
            "calibrate_table.py",
            "--source",
            "http://192.168.1.42:4747/video",
            "--output",
            "data/my_calibration.json",
            "--players",
            "5",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = calibrate_table.parse_args()
        self.assertEqual(args.source, "http://192.168.1.42:4747/video")
        self.assertEqual(args.output, "data/my_calibration.json")
        self.assertEqual(args.players, 5)

    def test_parse_args_source_required(self) -> None:
        with mock.patch.object(sys, "argv", ["calibrate_table.py"]):
            with self.assertRaises(SystemExit):
                calibrate_table.parse_args()

    def test_open_first_frame_from_image(self) -> None:
        frame = np.full((100, 200, 3), (40, 130, 60), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "table.png"
            cv2.imwrite(str(img_path), frame)
            loaded = calibrate_table.open_first_frame(str(img_path))
        self.assertEqual(loaded.shape, (100, 200, 3))


if __name__ == "__main__":
    unittest.main()
