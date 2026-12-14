"""CLI tool for 4-point table homography calibration and zone setup.

Workflow:

1. Open the first frame of the source (image file, video file, webcam index
   or HTTP/RTSP DroidCam URL).
2. Click the four table corners in order: top-left, top-right, bottom-right,
   bottom-left.
3. Press Enter/Space to confirm, ``r`` to reset, ``q`` to quit.
4. A homography to the canonical 1280x720 canvas is computed, default zones
   are generated, empty-table green statistics are estimated, and everything
   is saved as JSON via ``TableCalibration.save_json()``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Allow running as a plain script from anywhere in the repo.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.calibration import build_default_zones, compute_homography
from src.models import CANONICAL_CANVAS_SIZE, TableCalibration
from src.segmentation import TableSegmenter
from src.video_source import VideoSource

CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Calibrate Blackjack table homography and zones.")
    parser.add_argument("--source", required=True, help="Video path, image path, or camera URL/index.")
    parser.add_argument("--output", default="configs/calibration.json", help="Output calibration JSON path.")
    parser.add_argument("--players", type=int, default=3, help="Number of player zones (minimum 3).")
    return parser.parse_args(argv)


def open_first_frame(source: str) -> np.ndarray:
    """Load a single BGR frame from an image path, video path, or camera URL."""
    path = Path(source)
    if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Cannot read image file: {source!r}")
        return frame

    # Video file, webcam index, or HTTP/RTSP stream.
    with VideoSource(source) as video:
        ok, frame = video.read()
    if not ok or frame is None:
        raise RuntimeError(f"Cannot read a frame from source: {source!r}")
    return frame


def collect_corners(
    frame_bgr: np.ndarray,
    window_name: str = "Calibrate table corners",
) -> list[tuple[float, float]] | None:
    """Interactive corner picker.

    Click the four table corners (top-left, top-right, bottom-right,
    bottom-left). Keys:

    - ``r``: reset all picked corners
    - Enter or Space: confirm and return the corners
    - ``q`` or window close: abort with ``None``

    Returns:
        The four ``(x, y)`` corners, or ``None`` if the user aborted.
    """
    corners: list[tuple[float, float]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append((float(x), float(y)))

    display = frame_bgr.copy()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            preview = display.copy()
            # Draw picked corner markers and guide lines.
            for corner_index, (corner_x, corner_y) in enumerate(corners):
                cv2.circle(preview, (int(corner_x), int(corner_y)), 6, (0, 0, 255), -1)
                cv2.putText(
                    preview,
                    CORNER_NAMES[corner_index],
                    (int(corner_x) + 10, int(corner_y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
            if len(corners) >= 2:
                corner_points = np.array(corners, dtype=np.int32)
                cv2.polylines(preview, [corner_points], False, (0, 255, 255), 2)
            status = f"{len(corners)}/4 corners - r: reset, Enter/Space: confirm, q: quit"
            cv2.putText(preview, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32) and len(corners) == 4:  # Enter / Space
                return corners
            if key == ord("r"):
                corners.clear()
            elif key == ord("q"):
                return None
            elif cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    """Entry point for table calibration."""
    args = parse_args()

    frame = open_first_frame(args.source)

    corners = collect_corners(frame)
    if corners is None or len(corners) != 4:
        print("Calibration aborted; no corners selected.")
        return

    homography = compute_homography(corners, CANONICAL_CANVAS_SIZE)
    zones = build_default_zones(
        canvas_width=CANONICAL_CANVAS_SIZE[0],
        canvas_height=CANONICAL_CANVAS_SIZE[1],
        num_players=args.players,
    )

    # Estimate green-felt statistics from the (empty) table frame. Warp first
    # so only the table felt inside the calibrated quad is sampled, instead of
    # the unwarped surround (room, players, background).
    warped_frame = cv2.warpPerspective(frame, homography, CANONICAL_CANVAS_SIZE)
    segmenter = TableSegmenter({})
    segmenter.calibrate_background(warped_frame)
    green_bgr_mean = [float(v) for v in segmenter.green_bgr_mean]
    hsv_green_lower = [int(v) for v in segmenter.hsv_green_lower]
    hsv_green_upper = [int(v) for v in segmenter.hsv_green_upper]

    calibration = TableCalibration(
        canvas_width=CANONICAL_CANVAS_SIZE[0],
        canvas_height=CANONICAL_CANVAS_SIZE[1],
        src_corners=[(float(x), float(y)) for x, y in corners],
        homography=[[float(v) for v in row] for row in homography],
        zones=zones,
        green_bgr_mean=green_bgr_mean,
        hsv_green_lower=hsv_green_lower,
        hsv_green_upper=hsv_green_upper,
    )
    calibration.save_json(args.output)
    print(f"Calibration saved to {args.output}")
    print(f"  corners: {corners}")
    print(f"  zones: {[z.zone_id for z in zones]}")


if __name__ == "__main__":
    main()
