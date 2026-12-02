from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from loguru import logger


class CameraSource:
    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        backend: str = "auto",
        low_latency_exposure: bool = False,
        fps: int = 30,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.backend = backend
        self._capture: cv2.VideoCapture | None = None
        self.low_latency_exposure = low_latency_exposure
        self.fps = fps
        self.backend_name = "unknown"
        self.open_ms = 0.0

    @property
    def opened(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def _backends(self) -> list[int | None]:
        """Preferred order.

        On Windows Media Foundation delivers 30 FPS on cameras where
        DirectShow is stuck at 10 FPS, so it is tried first.
        """
        if sys.platform != "win32":
            return [None]
        msmf = getattr(cv2, "CAP_MSMF", None)
        dshow = getattr(cv2, "CAP_DSHOW", None)
        if self.backend == "dshow":
            ids = [dshow] if dshow is not None else []
        elif self.backend == "msmf":
            ids = [msmf] if msmf is not None else []
        else:
            ids = [msmf, dshow]
        ordered = [backend for backend in ids if backend is not None]
        ordered.append(None)
        return ordered

    def open(self) -> bool:
        started = time.perf_counter()
        for backend_id in self._backends():
            try:
                capture = (
                    cv2.VideoCapture(self.index)
                    if backend_id is None
                    else cv2.VideoCapture(self.index, backend_id)
                )
            except Exception:
                logger.exception("Camera backend {} unavailable", backend_id)
                continue
            if not capture.isOpened():
                capture.release()
                continue
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, 30)
            try:
                if self.fps > 30:
                    reported = float(capture.get(cv2.CAP_PROP_FPS) or 0)
                    if reported >= self.fps * 0.9:
                        capture.set(cv2.CAP_PROP_FPS, float(self.fps))
                    else:
                        logger.warning(
                            "Camera reports {}fps, cannot use {}fps; keeping default",
                            reported, self.fps,
                        )
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if self.low_latency_exposure:
                # Shorter exposure reduces motion blur on fast gestures.
                try:
                    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                    capture.set(cv2.CAP_PROP_EXPOSURE, -6)
                except Exception:
                    pass
            timeout_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
            if timeout_prop is not None:
                try:
                    capture.set(timeout_prop, 1500)
                except Exception:
                    pass

            # Some backends open successfully but never deliver a frame;
            # Do not probe a frame here: on Windows MSMF the first read can
            # take seconds. The capture loop already retries a backend that
            # delivers no frames within 2 seconds.
            self._capture = capture
            name = "default" if backend_id is None else (
                "MSMF" if backend_id == getattr(cv2, "CAP_MSMF", -1)
                else "DirectShow" if backend_id == getattr(cv2, "CAP_DSHOW", -1)
                else str(backend_id)
            )
            self.backend_name = name
            self.open_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "Camera {} opened via {}: {}x{}", self.index, name, self.width, self.height
            )
            return True
        logger.error("Cannot open camera index {}", self.index)
        return False

    def read(self) -> np.ndarray | None:
        if self._capture is None:
            return None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            # MSMF can hold the device briefly after release; a short pause
            # makes an immediate reopen (restart / self-check) reliable.
            time.sleep(0.25)
            logger.info("Camera released")
