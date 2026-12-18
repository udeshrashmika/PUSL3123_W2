"""Detect frontal faces using an OpenCV Haar cascade."""

from pathlib import Path

import cv2
import numpy as np

from src.application.config import (
    FACE_SCALE_FACTOR,
    FACE_MIN_NEIGHBORS,
    MIN_FACE_SIZE,
)


class FaceDetector:
    """Detect face bounding boxes in webcam frames."""

    def __init__(
        self,
        cascade_path=None,
        scale_factor=FACE_SCALE_FACTOR,
        min_neighbors=FACE_MIN_NEIGHBORS,
        min_size=MIN_FACE_SIZE,
    ):

        if cascade_path is None:
            cascade_path = (
                Path(cv2.data.haarcascades)
                / "haarcascade_frontalface_default.xml"
            )

        self.cascade_path = Path(cascade_path)

        if not self.cascade_path.is_file():
            raise FileNotFoundError(
                f"Face detector missing: {self.cascade_path}"
            )

        if scale_factor <= 1:
            raise ValueError("Scale factor must exceed one.")

        if min_neighbors < 0:
            raise ValueError("Invalid minimum neighbors.")

        if len(min_size) != 2 or min(min_size) <= 0:
            raise ValueError("Invalid minimum face size.")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        self.detector = cv2.CascadeClassifier(
            str(self.cascade_path)
        )

        if self.detector.empty():
            raise RuntimeError("Face detector loading failed.")

    @staticmethod
    def to_grayscale(frame):
        """Convert a valid BGR frame to grayscale."""

        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")

        if frame.size == 0:
            raise ValueError("Empty frame received.")

        if frame.dtype != np.uint8:
            raise ValueError("Frame must use uint8 pixels.")

        if frame.ndim == 2:
            return frame

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        raise ValueError("Unsupported frame dimensions.")

    def detect(self, frame):
        """Return detected faces as x, y, width, height tuples."""

        gray = self.to_grayscale(frame)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )

        return [
            tuple(int(value) for value in face)
            for face in faces
        ]

    @staticmethod
    def crop_face(frame, box):
        """Extract a face without changing the original frame."""

        gray = FaceDetector.to_grayscale(frame)

        x, y, width, height = box

        if width <= 0 or height <= 0:
            raise ValueError("Invalid face dimensions.")

        frame_height, frame_width = gray.shape

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(frame_width, x + width)
        y2 = min(frame_height, y + height)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Face outside frame boundaries.")

        return gray[y1:y2, x1:x2].copy()
