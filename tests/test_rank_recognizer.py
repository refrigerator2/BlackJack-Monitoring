"""Milestone M2 tests: 13-rank NCC template recognition and capture CLI.

All tests generate synthetic grayscale rank templates and perturbed BGR corner
patches in memory/tempdir — no physical deck photos required.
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
import capture_templates  # noqa: E402

from src.models import VALID_RANKS, load_config
from src.rank_recognizer import RankRecognizer

CONFIG_PATH = REPO_ROOT / "configs" / "default_config.yaml"
TEMPLATE_SIZE = (48, 72)  # (width, height) matching configs/default_config.yaml


def render_rank_glyph(
    rank: str,
    size: tuple[int, int] = TEMPLATE_SIZE,
    bg_val: int = 240,
    fg_val: int = 25,
) -> np.ndarray:
    """Render a clean synthetic grayscale rank template of shape (H, W)."""
    w, h = size
    img = np.full((h, w), bg_val, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.05 if rank != "10" else 0.85
    thickness = 3 if rank != "10" else 2
    (tw, th), baseline = cv2.getTextSize(rank, font, scale, thickness)
    org = (max(2, (w - tw) // 2), max(th + 2, (h + th) // 2 - 4))
    cv2.putText(img, rank, org, font, scale, fg_val, thickness, cv2.LINE_AA)
    return img


def populate_templates_dir(directory: Path) -> dict[str, np.ndarray]:
    """Write all 13 synthetic rank templates (<RANK>.png) into `directory`."""
    templates: dict[str, np.ndarray] = {}
    for rank in VALID_RANKS:
        tpl = render_rank_glyph(rank)
        cv2.imwrite(str(directory / f"{rank}.png"), tpl)
        templates[rank] = tpl
    return templates


def rotate_patch(patch_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a BGR patch around its center, filling borders with white card stock."""
    h, w = patch_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        patch_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(240, 240, 240),
    )


class TestRankRecognizer(unittest.TestCase):
    """M2 tests for RankRecognizer template loading, NCC matching, and robustness."""

    def setUp(self) -> None:
        cfg = load_config(CONFIG_PATH)
        self.config = dict(cfg["rank_recognizer"])
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.templates_dir = Path(self.tmp_dir.name)
        self.templates = populate_templates_dir(self.templates_dir)
        self.recognizer = RankRecognizer(self.config)
        self.recognizer.load_templates(self.templates_dir)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_load_templates_missing_dir_raises(self) -> None:
        rec = RankRecognizer(self.config)
        with self.assertRaises((FileNotFoundError, ValueError, RuntimeError)):
            rec.load_templates(Path(self.tmp_dir.name) / "does_not_exist")

    def test_load_templates_incomplete_set_raises(self) -> None:
        with tempfile.TemporaryDirectory() as partial_dir:
            cv2.imwrite(str(Path(partial_dir) / "A.png"), render_rank_glyph("A"))
            rec = RankRecognizer(self.config)
            with self.assertRaises((FileNotFoundError, ValueError, RuntimeError)):
                rec.load_templates(partial_dir)

    def test_recognize_all_13_clean_ranks(self) -> None:
        threshold = float(self.config["ncc_threshold"])
        for rank in VALID_RANKS:
            with self.subTest(rank=rank):
                patch_bgr = cv2.cvtColor(self.templates[rank], cv2.COLOR_GRAY2BGR)
                pred, score = self.recognizer.recognize_corner(patch_bgr)
                self.assertEqual(pred, rank)
                self.assertGreaterEqual(score, threshold)
                self.assertLessEqual(score, 1.0 + 1e-6)

    def test_recognize_under_brightness_shift(self) -> None:
        for factor in (0.75, 1.25):
            for rank in VALID_RANKS:
                with self.subTest(rank=rank, factor=factor):
                    gray = np.clip(self.templates[rank].astype(np.float32) * factor, 0, 255).astype(np.uint8)
                    patch_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    pred, score = self.recognizer.recognize_corner(patch_bgr)
                    self.assertEqual(pred, rank)
                    self.assertGreaterEqual(score, float(self.config["ncc_threshold"]))

    def test_recognize_under_gaussian_blur(self) -> None:
        correct = 0
        for rank in VALID_RANKS:
            blurred = cv2.GaussianBlur(self.templates[rank], (5, 5), 0)
            patch_bgr = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
            pred, _ = self.recognizer.recognize_corner(patch_bgr)
            if pred == rank:
                correct += 1
        self.assertGreaterEqual(correct, 12, f"Expected >=12/13 blurred ranks correct, got {correct}/13")

    def test_recognize_under_rotation(self) -> None:
        # Roadmap §8 requires robustness up to ±15 deg via multi-angle NCC.
        for angle in (-12.0, 12.0, -15.0, 15.0):
            correct = 0
            for rank in VALID_RANKS:
                patch_bgr = rotate_patch(
                    cv2.cvtColor(self.templates[rank], cv2.COLOR_GRAY2BGR),
                    angle,
                )
                pred, _ = self.recognizer.recognize_corner(patch_bgr)
                if pred == rank:
                    correct += 1
            self.assertGreaterEqual(
                correct,
                11,
                f"At rotation {angle} deg, expected >=11/13 correct, got {correct}/13",
            )

    def test_hard_rank_pairs_disambiguation(self) -> None:
        # Verify 10, 6 vs 9, and J/Q/K are cleanly separated under slight noise.
        rng = np.random.default_rng(123)
        for rank in ("10", "6", "9", "J", "Q", "K"):
            with self.subTest(rank=rank):
                noisy = np.clip(
                    self.templates[rank].astype(np.float32)
                    + rng.normal(0.0, 8.0, self.templates[rank].shape),
                    0,
                    255,
                ).astype(np.uint8)
                patch_bgr = cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)
                pred, score = self.recognizer.recognize_corner(patch_bgr)
                self.assertEqual(pred, rank)
                self.assertGreaterEqual(score, float(self.config["ncc_threshold"]))

    def test_reject_blank_and_noise_patches(self) -> None:
        blank = np.full((TEMPLATE_SIZE[1], TEMPLATE_SIZE[0], 3), 240, dtype=np.uint8)
        pred_blank, _ = self.recognizer.recognize_corner(blank)
        self.assertIsNone(pred_blank)

        rng = np.random.default_rng(99)
        noise = rng.integers(0, 256, size=(TEMPLATE_SIZE[1], TEMPLATE_SIZE[0], 3), dtype=np.uint8)
        pred_noise, _ = self.recognizer.recognize_corner(noise)
        self.assertIsNone(pred_noise)


class TestCaptureTemplatesScript(unittest.TestCase):
    """Smoke tests for scripts/capture_templates.py CLI arguments."""

    def test_parse_args_defaults(self) -> None:
        with mock.patch.object(sys, "argv", ["capture_templates.py", "--image", "ref.png"]):
            args = capture_templates.parse_args()
        self.assertEqual(args.image, "ref.png")
        self.assertEqual(args.output, "assets/templates")

    def test_parse_args_image_required(self) -> None:
        with mock.patch.object(sys, "argv", ["capture_templates.py"]):
            with self.assertRaises(SystemExit):
                capture_templates.parse_args()


if __name__ == "__main__":
    unittest.main()
