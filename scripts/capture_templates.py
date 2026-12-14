"""CLI tool to extract and normalize the 13 calibrated rank templates."""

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

from src.models import VALID_RANKS

#: Canonical corner-index ROI size (width, height) matching
#: ``card_detector.corner_roi_width`` / ``card_detector.corner_roi_height``
#: in configs/default_config.yaml.
CORNER_ROI_SIZE: tuple[int, int] = (48, 72)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Capture 13-rank templates from a reference photo.")
    parser.add_argument("--image", required=True, help="Path to reference image containing deck cards.")
    parser.add_argument("--output", default="assets/templates", help="Directory to save rank templates.")
    return parser.parse_args()


def normalize_corner_patch(patch_bgr: np.ndarray, size: tuple[int, int] = CORNER_ROI_SIZE) -> np.ndarray:
    """Convert a BGR corner-index crop to a normalized grayscale template.

    The patch is resized to ``(width, height)`` = ``(48, 72)`` and contrast is
    stretched across the full 0..255 range so templates are illumination-
    invariant before NCC matching.
    """
    width, height = size
    patch_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    resized_patch = cv2.resize(patch_gray, (width, height), interpolation=cv2.INTER_AREA)
    min_pixel, max_pixel = float(resized_patch.min()), float(resized_patch.max())
    if max_pixel > min_pixel:
        resized_patch = np.clip(
            (resized_patch - min_pixel) * (255.0 / (max_pixel - min_pixel)), 0, 255
        )
    return resized_patch.astype(np.uint8)


def capture_rank_template(image_bgr: np.ndarray, rank: str, size: tuple[int, int] = CORNER_ROI_SIZE) -> np.ndarray | None:
    """Interactively select the corner index for ``rank`` and normalize it.

    Returns the normalized grayscale template, or ``None`` if the user
    skipped the selection (empty ROI).
    """
    window = f"Capture rank '{rank}' — drag a box around the corner index, ENTER to confirm, C to skip"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.imshow(window, image_bgr)
    cv2.setWindowTitle(window, window)
    roi = cv2.selectROI(window, image_bgr, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()

    roi_x, roi_y, roi_width, roi_height = (int(v) for v in roi)
    if roi_width <= 1 or roi_height <= 1:
        return None
    return normalize_corner_patch(
        image_bgr[roi_y : roi_y + roi_height, roi_x : roi_x + roi_width], size
    )


def main() -> None:
    """Entry point for template capture."""
    args = parse_args()

    image_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read reference image: {args.image}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for rank in VALID_RANKS:
        template = capture_rank_template(image_bgr, rank)
        if template is None:
            print(f"Skipped rank '{rank}' (no ROI selected).")
            continue
        out_path = output_dir / f"{rank}.png"
        cv2.imwrite(str(out_path), template)
        saved.append(rank)
        print(f"Saved {out_path} ({template.shape[1]}x{template.shape[0]} grayscale).")

    missing = [rank for rank in VALID_RANKS if rank not in saved]
    if missing:
        print(f"WARNING: {len(missing)} rank template(s) not captured: {', '.join(missing)}")
    else:
        print(f"Captured all {len(VALID_RANKS)} rank templates into '{output_dir}'.")


if __name__ == "__main__":
    main()
