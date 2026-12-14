"""Green-felt background subtraction and morphological foreground segmentation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.models import ZoneConfig

# Fallback segmentation parameters (used when a key is missing from config).
_DEFAULTS: dict[str, Any] = {
    "hsv_green_lower": [35, 40, 40],
    "hsv_green_upper": [90, 255, 255],
    "bgr_color_tolerance": 35.0,
    "morph_open_kernel": 3,
    "morph_close_kernel": 7,
    "min_card_area_px": 1800,
}

# Named thresholds used during background calibration and uncalibrated fallback.
_MAD_MULTIPLIER: float = 3.0
_MIN_GREEN_SATURATION: int = 35
_FALLBACK_GREEN_MARGIN: int = 15


class TableSegmenter:
    """Segments playing cards from the uniform green table surface.

    The segmenter combines two classical cues:

    1. An HSV green-hue mask (auto-calibrated from an empty-table frame, or
       taken from ``configs/default_config.yaml``).
    2. A per-channel BGR color-distance tolerance against the measured felt
       mean color.

    Pixels that match *either* cue are considered table felt; everything else
    is foreground (cards, chips, hands...). The combined mask is cleaned with
    morphological open/close and blobs smaller than ``min_card_area_px`` are
    dropped.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        # Populated by calibrate_background(); None until calibrated.
        self.green_bgr_mean: np.ndarray | None = None
        self.hsv_green_lower: np.ndarray | None = None
        self.hsv_green_upper: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    # Configuration access
    # ------------------------------------------------------------------ #

    def _param(self, key: str) -> Any:
        """Return a segmentation parameter from config, with fallback default."""
        value = self.config.get(key, _DEFAULTS[key])
        return value

    # ------------------------------------------------------------------ #
    # Background calibration
    # ------------------------------------------------------------------ #

    def calibrate_background(self, empty_warped_bgr: np.ndarray) -> None:
        """Estimate green-felt BGR/HSV statistics from an empty table frame.

        Stores:

        - ``green_bgr_mean``: per-channel BGR mean of the felt.
        - ``hsv_green_lower`` / ``hsv_green_upper``: adaptive HSV bounds
          derived from the median and median absolute deviation (MAD) of the
          felt's HSV values, clamped so the range stays sane. A non-zero
          saturation floor is kept so that white/gray cards are not matched
          as green felt.
        """
        if empty_warped_bgr is None or empty_warped_bgr.size == 0:
            raise ValueError("empty_warped_bgr must be a non-empty BGR image")

        if empty_warped_bgr.ndim != 3 or empty_warped_bgr.shape[2] != 3:
            raise ValueError("empty_warped_bgr must have shape (H, W, 3)")

        # BGR mean of the felt.
        self.green_bgr_mean = (
            empty_warped_bgr.reshape(-1, 3).mean(axis=0).astype(np.float64)
        )

        # Adaptive HSV bounds from median +/- 3*MAD, clamped to valid ranges.
        hsv_image = cv2.cvtColor(empty_warped_bgr, cv2.COLOR_BGR2HSV)
        hsv_pixels = hsv_image.reshape(-1, 3).astype(np.float64)
        median_hsv = np.median(hsv_pixels, axis=0)
        mad_hsv = np.median(np.abs(hsv_pixels - median_hsv), axis=0)

        lower_hsv = median_hsv - _MAD_MULTIPLIER * mad_hsv
        upper_hsv = median_hsv + _MAD_MULTIPLIER * mad_hsv

        # Hues wrap around 0/180 in OpenCV; keep the green window sane.
        lower_hsv = np.clip(lower_hsv, [30, 0, 0], [180, 255, 255])
        upper_hsv = np.clip(upper_hsv, [30, 0, 0], [180, 255, 255])
        if int(lower_hsv[0]) > int(upper_hsv[0]):  # degenerate hue range -> default green
            lower_hsv[0], upper_hsv[0] = 35, 90
        # Keep a non-zero saturation floor so white/gray cards are not matched
        # as green felt; allow the full saturation range on the upper bound.
        lower_hsv[1] = max(int(lower_hsv[1]), _MIN_GREEN_SATURATION)
        upper_hsv[1] = 255
        lower_hsv[2], upper_hsv[2] = 0, 255

        self.hsv_green_lower = lower_hsv.astype(int)
        self.hsv_green_upper = upper_hsv.astype(int)

    # ------------------------------------------------------------------ #
    # Foreground segmentation
    # ------------------------------------------------------------------ #

    def _felt_mask(self, warped_bgr: np.ndarray) -> np.ndarray:
        """Return a 0/255 mask of pixels considered green felt."""
        hsv_image = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)

        if self.hsv_green_lower is not None and self.hsv_green_upper is not None:
            lower_hsv = self.hsv_green_lower.astype(np.uint8)
            upper_hsv = self.hsv_green_upper.astype(np.uint8)
        else:
            lower_hsv = np.asarray(self._param("hsv_green_lower"), dtype=np.uint8)
            upper_hsv = np.asarray(self._param("hsv_green_upper"), dtype=np.uint8)
        hsv_felt_mask = cv2.inRange(hsv_image, lower_hsv, upper_hsv)

        # BGR color-distance tolerance against the measured felt mean.
        if self.green_bgr_mean is not None:
            color_tolerance = float(self._param("bgr_color_tolerance"))
            # Cast the frame to float64 so it compares cleanly against the
            # float64 felt mean (cv2.absdiff requires matching dtypes).
            color_diff = cv2.absdiff(
                warped_bgr.astype(np.float64),
                self.green_bgr_mean.astype(np.float64),
            )
            # Pixels *within* color_tolerance of the felt mean are felt -> THRESH_BINARY_INV.
            bgr_felt_mask = cv2.threshold(
                color_diff.max(axis=2), color_tolerance, 255, cv2.THRESH_BINARY_INV
            )[1]
        else:
            # No calibration: derive a felt mask from a green-dominant heuristic
            # (green channel clearly above blue and red).
            blue, green, red = cv2.split(warped_bgr)
            green_dominance = cv2.subtract(
                green.astype(np.int16), np.maximum(blue, red).astype(np.int16)
            )
            bgr_felt_mask = cv2.threshold(
                green_dominance,
                _FALLBACK_GREEN_MARGIN,
                255,
                cv2.THRESH_BINARY,
            )[1].astype(np.uint8)

        # A pixel is felt if either cue says so.
        return cv2.bitwise_or(hsv_felt_mask, bgr_felt_mask)

    def segment_foreground(self, warped_bgr: np.ndarray) -> np.ndarray:
        """Return a binary uint8 mask (0/255) of non-background foreground objects.

        Steps: felt detection (HSV + BGR tolerance) -> invert -> morphological
        open then close -> removal of connected components smaller than
        ``min_card_area_px``.
        """
        if warped_bgr is None or warped_bgr.size == 0:
            raise ValueError("warped_bgr must be a non-empty BGR image")

        table_felt_mask = self._felt_mask(warped_bgr)
        foreground_mask = cv2.bitwise_not(table_felt_mask)

        # Morphological cleanup: open removes speckle, close fills card gaps.
        open_kernel_size = max(1, int(self._param("morph_open_kernel")))
        close_kernel_size = max(1, int(self._param("morph_close_kernel")))
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_kernel_size, open_kernel_size)
        )
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size)
        )
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, open_kernel)
        foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_CLOSE, close_kernel)

        # Drop small noise blobs.
        min_card_area = max(1, int(self._param("min_card_area_px")))
        num_labels, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(
            foreground_mask, connectivity=8
        )
        filtered_mask = np.zeros_like(foreground_mask)
        for label_id in range(1, num_labels):
            if component_stats[label_id, cv2.CC_STAT_AREA] >= min_card_area:
                filtered_mask[component_labels == label_id] = 255

        return filtered_mask

    # ------------------------------------------------------------------ #
    # Zone extraction
    # ------------------------------------------------------------------ #

    def extract_zone_mask(self, fg_mask: np.ndarray, zone: ZoneConfig) -> np.ndarray:
        """Return the portion of the global foreground mask inside ``zone.rect``.

        The result is **cropped to the zone rectangle**: the returned array has
        shape ``(rect_height, rect_width)`` (a sub-image of the canvas-sized
        ``fg_mask``), not a full-canvas masked image. Values are uint8 0/255.
        """
        x1, y1, x2, y2 = (int(v) for v in zone.rect)
        return fg_mask[y1:y2, x1:x2]
