"""
Improved frontal face detection using OpenCV Haar cascades.

Features:
- Frontal face detection
- Secondary eye verification
- Duplicate detection removal
- Multiple-face support
- Boundary-safe face cropping
"""

from pathlib import Path

import cv2
import numpy as np

from src.application.config import (
    FACE_SCALE_FACTOR,
    FACE_MIN_NEIGHBORS,
    MIN_FACE_SIZE,
)


class FaceDetector:

    def __init__(
        self,
        cascade_path=None,
        scale_factor=FACE_SCALE_FACTOR,
        min_neighbors=FACE_MIN_NEIGHBORS,
        min_size=MIN_FACE_SIZE,
        verify_eyes=True,
    ):

        cascade_root = Path(
            cv2.data.haarcascades
        )

        if cascade_path is None:

            cascade_path = (
                cascade_root
                / "haarcascade_frontalface_default.xml"
            )

        self.cascade_path = Path(
            cascade_path
        )

        if not self.cascade_path.is_file():

            raise FileNotFoundError(
                f"Face detector missing: {self.cascade_path}"
            )

        if scale_factor <= 1:

            raise ValueError(
                "Scale factor must exceed one."
            )

        if min_neighbors < 0:

            raise ValueError(
                "Invalid minimum neighbors."
            )

        if len(min_size) != 2 or min(min_size) <= 0:

            raise ValueError(
                "Invalid minimum face size."
            )

        self.scale_factor = scale_factor

        self.min_neighbors = min_neighbors

        self.min_size = min_size

        self.verify_eyes = verify_eyes

        self.detector = cv2.CascadeClassifier(
            str(self.cascade_path)
        )

        if self.detector.empty():

            raise RuntimeError(
                "Face detector loading failed."
            )

        self.eye_detector = None

        if self.verify_eyes:

            eye_paths = [
                cascade_root
                / "haarcascade_eye_tree_eyeglasses.xml",

                cascade_root
                / "haarcascade_eye.xml",
            ]

            for eye_path in eye_paths:

                if not eye_path.is_file():

                    continue

                detector = cv2.CascadeClassifier(
                    str(eye_path)
                )

                if not detector.empty():

                    self.eye_detector = detector

                    break

            if self.eye_detector is None:

                raise RuntimeError(
                    "Eye detector loading failed."
                )

    @staticmethod
    def to_grayscale(frame):

        if not isinstance(frame, np.ndarray):

            raise TypeError(
                "Frame must be a NumPy array."
            )

        if frame.size == 0:

            raise ValueError(
                "Empty frame received."
            )

        if frame.dtype != np.uint8:

            raise ValueError(
                "Frame must use uint8 pixels."
            )

        if frame.ndim == 2:

            return frame

        if frame.ndim == 3 and frame.shape[2] == 3:

            return cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

        raise ValueError(
            "Unsupported frame dimensions."
        )

    def verify_face(self, gray, box):

        x, y, w, h = box

        upper_height = max(
            1,
            int(h * 0.60)
        )

        face_region = gray[
            y:y + upper_height,
            x:x + w
        ]

        if face_region.size == 0:

            return False

        min_eye_size = max(
            10,
            int(w * 0.12)
        )

        eyes = self.eye_detector.detectMultiScale(
            face_region,

            scaleFactor=1.1,

            minNeighbors=5,

            minSize=(
                min_eye_size,
                min_eye_size
            )
        )

        if len(eyes) < 2:

            return False

        eye_centers = []

        for ex, ey, ew, eh in eyes:

            center_x = ex + ew / 2

            center_y = ey + eh / 2

            eye_centers.append(
                (center_x, center_y)
            )

        for i in range(len(eye_centers)):

            for j in range(i + 1, len(eye_centers)):

                eye1 = eye_centers[i]

                eye2 = eye_centers[j]

                horizontal_distance = abs(
                    eye1[0] - eye2[0]
                )

                vertical_distance = abs(
                    eye1[1] - eye2[1]
                )

                center_position = (
                    eye1[0] + eye2[0]
                ) / 2

                valid_distance = (
                    w * 0.25
                    <= horizontal_distance
                    <= w * 0.75
                )

                valid_alignment = (
                    vertical_distance
                    <= h * 0.16
                )

                valid_center = (
                    w * 0.30
                    <= center_position
                    <= w * 0.70
                )

                if (
                    valid_distance
                    and valid_alignment
                    and valid_center
                ):

                    return True

        return False

    @staticmethod
    def boxes_overlap(box1, box2):

        x1, y1, w1, h1 = box1

        x2, y2, w2, h2 = box2

        left = max(x1, x2)

        top = max(y1, y2)

        right = min(
            x1 + w1,
            x2 + w2
        )

        bottom = min(
            y1 + h1,
            y2 + h2
        )

        intersection = (
            max(0, right - left)
            * max(0, bottom - top)
        )

        area1 = w1 * h1

        area2 = w2 * h2

        union = (
            area1 + area2 - intersection
        )

        if union <= 0 or min(area1, area2) <= 0:

            return False

        iou = intersection / union

        containment = (
            intersection / min(area1, area2)
        )

        return (
            iou >= 0.35
            or containment >= 0.75
        )

    def remove_duplicates(self, faces):

        ordered_faces = sorted(
            faces,
            key=lambda face: face[2] * face[3],
            reverse=True
        )

        final_faces = []

        for candidate in ordered_faces:

            duplicate = any(
                self.boxes_overlap(
                    candidate,
                    existing
                )
                for existing in final_faces
            )

            if not duplicate:

                final_faces.append(
                    candidate
                )

        return final_faces

    def detect(self, frame):

        gray = self.to_grayscale(frame)

        frame_height, frame_width = gray.shape

        candidates = self.detector.detectMultiScale(

            gray,

            scaleFactor=self.scale_factor,

            minNeighbors=self.min_neighbors,

            minSize=self.min_size,
        )

        verified_faces = []

        for face in candidates:

            x, y, w, h = map(int, face)

            x1 = max(0, x)

            y1 = max(0, y)

            x2 = min(
                frame_width,
                x + w
            )

            y2 = min(
                frame_height,
                y + h
            )

            width = x2 - x1

            height = y2 - y1

            if (
                width < self.min_size[0]
                or height < self.min_size[1]
            ):

                continue

            box = (
                x1,
                y1,
                width,
                height
            )

            if self.verify_eyes:

                if not self.verify_face(
                    gray,
                    box
                ):

                    continue

            verified_faces.append(box)

        return self.remove_duplicates(
            verified_faces
        )


    @staticmethod
    def crop_face(frame, box):

        gray = FaceDetector.to_grayscale(
            frame
        )

        x, y, width, height = box

        if width <= 0 or height <= 0:

            raise ValueError(
                "Invalid face dimensions."
            )

        frame_height, frame_width = gray.shape

        x1 = max(0, x)

        y1 = max(0, y)

        x2 = min(
            frame_width,
            x + width
        )

        y2 = min(
            frame_height,
            y + height
        )

        if x2 <= x1 or y2 <= y1:

            raise ValueError(
                "Face outside frame boundaries."
            )

        return gray[
            y1:y2,
            x1:x2
        ].copy()