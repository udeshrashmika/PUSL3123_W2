"""Manage webcam capture and release camera resources."""

import cv2

from src.application.config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)


class Webcam:
    """Provide camera access with automatic resource cleanup."""

    def __init__(
        self,
        camera_index=CAMERA_INDEX,
        width=FRAME_WIDTH,
        height=FRAME_HEIGHT,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.capture = None

    def open(self):
        """Open the configured camera."""

        if self.is_open():
            return self

        self.capture = cv2.VideoCapture(self.camera_index)

        if not self.capture.isOpened():
            self.release()
            raise RuntimeError(
                "Cannot open webcam. Check camera permissions "
                "and close other applications using the camera."
            )

        try:
            self.capture.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                self.width,
            )

            self.capture.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                self.height,
            )
        except Exception:
            self.release()
            raise

        return self

    def is_open(self):
        """Return whether the camera is available."""

        return (
            self.capture is not None
            and self.capture.isOpened()
        )

    def read(self):
        """Capture one valid camera frame."""

        if not self.is_open():
            raise RuntimeError("Webcam is not open.")

        success, frame = self.capture.read()

        if not success or frame is None or frame.size == 0:
            raise RuntimeError("Unable to capture webcam frame.")

        return frame

    def release(self):
        """Release the active webcam."""

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
