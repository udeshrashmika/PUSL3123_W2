from pathlib import Path

import cv2
import numpy as np

from src.application.face_detector import FaceDetector


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "assets"
    / "yunet"
    / "face_detection_yunet_2023mar.onnx"
)


class YuNetFaceDetector:

    """Detect faces using OpenCV YuNet."""

    def __init__(
        self,
        model_path=MODEL_PATH,
        score_threshold=0.80,
        nms_threshold=0.30,
        min_face_size=48
    ):

        self.model_path = Path(model_path)

        self.min_face_size = min_face_size

        if not self.model_path.is_file():

            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}"
            )

        if not 0 < score_threshold <= 1:

            raise ValueError(
                "Invalid detection score threshold."
            )

        if not 0 < nms_threshold <= 1:

            raise ValueError(
                "Invalid NMS threshold."
            )

        if min_face_size <= 0:

            raise ValueError(
                "Invalid minimum face size."
            )

        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            5000
        )

        print("YuNet face detector initialized.")

    @staticmethod
    def to_grayscale(frame):

        return FaceDetector.to_grayscale(frame)

    def detect(self, frame):

        """Return current-frame face bounding boxes."""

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
                "Frame must contain uint8 pixels."
            )

        if frame.ndim == 2:

            image = cv2.cvtColor(
                frame,
                cv2.COLOR_GRAY2BGR
            )

        elif frame.ndim == 3 and frame.shape[2] == 3:

            image = frame

        else:

            raise ValueError(
                "Unsupported frame dimensions."
            )

        frame_height, frame_width = image.shape[:2]

        self.detector.setInputSize(
            (frame_width, frame_height)
        )

        _, detections = self.detector.detect(image)

        if detections is None:

            return []

        faces = []

        for detection in detections:

            if not np.isfinite(detection).all():

                continue

            x, y, width, height = detection[:4]

            x1 = max(
                0,
                int(np.floor(x))
            )

            y1 = max(
                0,
                int(np.floor(y))
            )

            x2 = min(
                frame_width,
                int(np.ceil(x + width))
            )

            y2 = min(
                frame_height,
                int(np.ceil(y + height))
            )

            face_width = x2 - x1

            face_height = y2 - y1

            if (
                face_width < self.min_face_size
                or face_height < self.min_face_size
            ):

                continue

            faces.append(
                (
                    x1,
                    y1,
                    face_width,
                    face_height
                )
            )

        faces.sort(
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        return faces

    @staticmethod
    def crop_face(frame, box):

        return FaceDetector.crop_face(
            frame,
            box
        )