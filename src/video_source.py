"""Unified video capture interface for .mp4 files and live DroidCam streams."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class VideoSource:
    """Wrapper around cv2.VideoCapture for recorded videos and live camera feeds.

    Supported ``source`` values:

    - ``.mp4`` (or any OpenCV-readable) file path, e.g. ``"data/table.mp4"``
    - USB webcam index as ``int`` (``0``) or a digit string (``"1"``)
    - HTTP/RTSP URL, e.g. DroidCam ``"http://192.168.1.42:4747/video"``
    """

    def __init__(self, source: str | int, target_fps: int | None = None) -> None:
        self.source = source
        self.target_fps = target_fps
        self._cap: cv2.VideoCapture | None = None

    def _resolve_source(self) -> str | int:
        """Normalize the source to something cv2.VideoCapture accepts.

        Digit strings such as ``"0"`` or ``"1"`` are treated as camera indices;
        everything else (paths, URLs) is passed through unchanged.
        """
        if isinstance(self.source, int):
            return int(self.source)
        text = self.source.strip()
        if text.isdigit():
            return int(text)
        return text

    def _open(self) -> cv2.VideoCapture:
        """Open the capture (lazily) and validate that it is usable."""
        if self._cap is not None and self._cap.isOpened():
            return self._cap

        resolved = self._resolve_source()
        cap = cv2.VideoCapture(resolved)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Cannot open video source: {self.source!r}. "
                "Expected an existing file path, a camera index, or an "
                "HTTP/RTSP (DroidCam) URL."
            )

        if self.target_fps:
            cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))

        self._cap = cap
        return cap

    def __enter__(self) -> VideoSource:
        self._open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next BGR frame from the video source."""
        cap = self._open()
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    @property
    def fps(self) -> float:
        """Return nominal frames per second of the stream."""
        cap = self._open()
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            # Cameras and some streams report 0 FPS; fall back to the
            # configured target so callers still get a sane nominal rate.
            fps = float(self.target_fps) if self.target_fps else 0.0
        return fps

    @property
    def frame_size(self) -> tuple[int, int]:
        """Return (width, height) of the raw input frames."""
        cap = self._open()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Video source {self.source!r} does not report a valid frame size."
            )
        return width, height

    def release(self) -> None:
        """Release underlying capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        return None
