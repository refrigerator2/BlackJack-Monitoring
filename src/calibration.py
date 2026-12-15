"""4-point table homography calibration and rectangular zone utilities."""

from __future__ import annotations

import cv2
import numpy as np

from src.models import CANONICAL_CANVAS_SIZE, TableCalibration, ZoneConfig


def compute_homography(
    src_corners: list[tuple[float, float]],
    canvas_size: tuple[int, int] = CANONICAL_CANVAS_SIZE,
) -> np.ndarray:
    """Compute a 3x3 perspective homography mapping src_corners to the canonical canvas.

    Args:
        src_corners: Four ``(x, y)`` corners of the table in the source frame,
            in clockwise order: top-left, top-right, bottom-right, bottom-left.
        canvas_size: ``(width, height)`` of the destination canvas; the four
            corners map onto ``(0, 0)``, ``(W-1, 0)``, ``(W-1, H-1)`` and
            ``(0, H-1)`` respectively.

    Returns:
        The ``3x3`` float64 homography matrix.
    """
    corners = np.asarray(src_corners, dtype=np.float64)
    if corners.shape != (4, 2):
        raise ValueError(
            "src_corners must contain exactly 4 (x, y) points ordered "
            f"TL, TR, BR, BL; got shape {corners.shape}"
        )
    if not np.all(np.isfinite(corners)):
        raise ValueError("src_corners must contain finite coordinates.")

    width, height = canvas_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid canvas_size: {canvas_size}")

    dst_corners = np.array(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float64,
    )

    try:
        homography = cv2.getPerspectiveTransform(
            corners.astype(np.float32), dst_corners.astype(np.float32)
        )
    except cv2.error as exc:
        raise ValueError(
            f"Cannot compute homography from the given corners: {exc}"
        ) from exc

    return homography.astype(np.float64)


def warp_table(frame_bgr: np.ndarray, calibration: TableCalibration) -> np.ndarray:
    """Warp a raw BGR frame into the canonical top-down table canvas."""
    homography = np.asarray(calibration.homography, dtype=np.float64)
    if homography.shape != (3, 3):
        raise ValueError(
            f"Calibration homography must be 3x3, got shape {homography.shape}"
        )
    canvas_size = (int(calibration.canvas_width), int(calibration.canvas_height))
    return cv2.warpPerspective(frame_bgr, homography, canvas_size)


def build_default_zones(
    canvas_width: int = CANONICAL_CANVAS_SIZE[0],
    canvas_height: int = CANONICAL_CANVAS_SIZE[1],
    num_players: int = 3,
) -> list[ZoneConfig]:
    """Generate default rectangular zones (DEALER top row, P1..PN bottom row).

    The dealer zone is centered in the top band of the canvas. Player zones are
    evenly spaced across the bottom band, one per player, with small gaps
    between them.
    """
    if num_players < 3:
        raise ValueError(f"num_players must be >= 3, got {num_players}")
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError(
            f"Invalid canvas dimensions: {(canvas_width, canvas_height)}"
        )

    margin_x = int(round(canvas_width * 0.05))
    margin_y = int(round(canvas_height * 0.05))
    usable_width = canvas_width - 2 * margin_x
    usable_height = canvas_height - 2 * margin_y

    # Dealer zone: centered block in the top band.
    dealer_width = int(round(usable_width * 0.45))
    dealer_height = int(round(usable_height * 0.35))
    dealer_x1 = margin_x + (usable_width - dealer_width) // 2
    dealer_y1 = margin_y
    zones: list[ZoneConfig] = [
        ZoneConfig(
            zone_id="DEALER",
            role="dealer",
            rect=(
                dealer_x1,
                dealer_y1,
                dealer_x1 + dealer_width,
                dealer_y1 + dealer_height,
            ),
        )
    ]

    # Player zones: evenly spaced along the bottom band.
    player_band_y1 = margin_y + usable_height - int(round(usable_height * 0.40))
    player_band_y2 = margin_y + usable_height
    player_slot_width = usable_width / num_players
    player_zone_width = int(round(player_slot_width * 0.82))
    for player_index in range(num_players):
        center_x = margin_x + int(round(player_slot_width * (player_index + 0.5)))
        x1 = max(margin_x, center_x - player_zone_width // 2)
        x2 = min(canvas_width - margin_x, x1 + player_zone_width)
        zones.append(
            ZoneConfig(
                zone_id=f"P{player_index + 1}",
                role="player",
                rect=(x1, player_band_y1, x2, player_band_y2),
            )
        )

    return zones
