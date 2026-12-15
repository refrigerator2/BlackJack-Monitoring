"""13-rank template matching (NCC) and classical disambiguation rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.models import VALID_RANKS

#: Multi-angle sweep range covering the ±15 deg rotation tolerance (roadmap §8),
#: sampled at a 3 deg step.
ROTATION_ANGLES_DEG: tuple[float, ...] = tuple(range(-15, 16, 3))

#: Grayscale patches with a standard deviation below this are treated as
#: flat/blank (no usable corner-index ink) and rejected outright.
_MIN_PATCH_STD: float = 2.0

#: Column ink-coverage threshold used by the ``10`` aspect-ratio check.
_TEN_INK_COL_THRESHOLD: int = 128


def _project_column_ink(patch: np.ndarray) -> np.ndarray:
    """Return per-column dark-ink counts for a grayscale patch."""
    return np.count_nonzero(patch < _TEN_INK_COL_THRESHOLD, axis=0)


def _ink_extent(profile: np.ndarray, threshold: float = 1.0) -> tuple[float, float]:
    """Return (first, last) column index whose ink count exceeds ``threshold``."""
    active = np.flatnonzero(profile > threshold)
    if active.size == 0:
        return 0.0, -1.0
    return float(active[0]), float(active[-1])


class RankRecognizer:
    """Matches oriented corner-index patches against calibrated 13-rank templates."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.templates: dict[str, np.ndarray] = {}
        self.template_shape: tuple[int, int] | None = None

    # ------------------------------------------------------------------
    # Template loading
    # ------------------------------------------------------------------
    def load_templates(self, templates_dir: str | Path) -> None:
        """Load calibrated grayscale rank templates (A, 2..10, J, Q, K)."""
        templates_path = Path(templates_dir)
        if not templates_path.is_dir():
            raise FileNotFoundError(f"Templates directory not found: {templates_path}")

        loaded_templates: dict[str, np.ndarray] = {}
        missing_ranks: list[str] = []
        for rank in VALID_RANKS:
            template_file = templates_path / f"{rank}.png"
            if not template_file.is_file():
                missing_ranks.append(rank)
                continue
            template_gray = cv2.imread(str(template_file), cv2.IMREAD_GRAYSCALE)
            if template_gray is None or template_gray.size == 0:
                raise ValueError(f"Could not read grayscale template image: {template_file}")
            loaded_templates[rank] = template_gray

        if missing_ranks:
            raise ValueError(
                f"Missing rank template(s) in '{templates_path}': {', '.join(missing_ranks)}"
            )

        template_shapes = {template.shape for template in loaded_templates.values()}
        if len(template_shapes) > 1:
            raise ValueError(f"Template size mismatch across ranks: {sorted(template_shapes)}")

        self.templates = loaded_templates
        self.template_shape = next(iter(loaded_templates.values())).shape

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------
    def recognize_corner(self, corner_patch_bgr: np.ndarray) -> tuple[str | None, float]:
        """Return (best_rank, ncc_score) for a rectified corner-index crop."""
        if not self.templates:
            raise RuntimeError("Templates not loaded; call load_templates() first.")

        patch_gray = self._to_grayscale(corner_patch_bgr)

        # Guard against flat/blank low-variance patches: NCC is undefined on
        # constant input and random noise can never reach the NCC threshold.
        if patch_gray.size == 0 or float(patch_gray.std()) < _MIN_PATCH_STD:
            return (None, 0.0)

        # Normalize the patch to the calibrated template resolution.
        template_height, template_width = self.template_shape  # type: ignore[union-attr]
        if patch_gray.shape != (template_height, template_width):
            patch_gray = cv2.resize(
                patch_gray, (template_width, template_height), interpolation=cv2.INTER_AREA
            )

        best_rank: str | None = None
        best_score = -1.0
        scores_by_rank: dict[str, float] = {}

        for angle_deg in ROTATION_ANGLES_DEG:
            rotated_patch = self._rotate_patch(patch_gray, angle_deg)
            for rank, template_gray in self.templates.items():
                match_map = cv2.matchTemplate(
                    rotated_patch, template_gray, cv2.TM_CCOEFF_NORMED
                )
                score = float(match_map.max())
                scores_by_rank[rank] = max(scores_by_rank.get(rank, -1.0), score)
                if score > best_score:
                    best_score = score
                    best_rank = rank

        # Disambiguation pass when the top-2 ranks are nearly tied.
        ranked_candidates = sorted(
            scores_by_rank.items(), key=lambda item: item[1], reverse=True
        )
        top_rank, top_score = ranked_candidates[0]
        second_rank, second_score = ranked_candidates[1]
        if top_score - second_score < float(self.config.get("ambiguity_margin", 0.05)):
            resolved_rank = self._disambiguate(top_rank, second_rank, patch_gray)
            if resolved_rank is not None:
                best_rank = resolved_rank

        ncc_threshold = float(self.config.get("ncc_threshold", 0.62))
        if best_score >= ncc_threshold and best_rank is not None:
            return (best_rank, min(best_score, 1.0))
        return (None, max(best_score, 0.0))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_grayscale(patch_bgr: np.ndarray) -> np.ndarray:
        """Convert an input patch (BGR or grayscale) to grayscale uint8."""
        if patch_bgr.ndim == 3:
            return cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        if patch_bgr.ndim == 2:
            return patch_bgr
        raise ValueError(f"Unsupported patch shape: {patch_bgr.shape}")

    @staticmethod
    def _rotate_patch(patch_gray: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate a grayscale patch around its center, replicating border pixels."""
        if angle_deg == 0.0:
            return patch_gray
        height, width = patch_gray.shape[:2]
        rotation_matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
        return cv2.warpAffine(
            patch_gray,
            rotation_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _disambiguate(
        self,
        top_rank: str,
        second_rank: str,
        gray: np.ndarray,
    ) -> str | None:
        """Break near-ties between visually similar rank pairs.

        Returns the winning rank, or ``None`` when the classical rules do not
        apply to the tied pair (caller keeps the top NCC result).
        """
        pair = {top_rank, second_rank}

        # ``10`` is the only two-digit rank: its corner index is markedly
        # wider relative to its height than any single-glyph rank.
        if "10" in pair:
            other = second_rank if top_rank == "10" else top_rank
            ten_ratio = self._ten_aspect_ratio(gray)
            min_ratio = float(self.config.get("ten_min_aspect_ratio", 0.85))
            if ten_ratio >= min_ratio:
                return "10"
            if ten_ratio < min_ratio:
                return other
            return None

        # J / Q / K share a similar single-glyph silhouette; fall back to the
        # higher NCC score (already the top-ranked candidate).
        return top_rank

    def _ten_aspect_ratio(self, gray: np.ndarray) -> float:
        """Ink-column span / image width — wide (>= ~0.85) only for ``10``."""
        profile = _project_column_ink(gray)
        first, last = _ink_extent(profile)
        if last <= first:
            return 0.0
        return (last - first + 1.0) / float(gray.shape[1])
