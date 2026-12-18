"""
Real-time facial expression recognition display.

Simple webcam interface with green bounding boxes,
expression labels and temporal prediction smoothing.
"""

import math
import time

from types import SimpleNamespace

import cv2
import numpy as np

from src.application.config import (
    BOX_THICKNESS,
    CLASS_NAMES,
)


class ApplicationDisplay:

    WIDTH = 640
    HEIGHT = 480

    BOX_COLOR = (0, 255, 0)
    TEXT_COLOR = (0, 255, 0)

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    FONT_SCALE = 0.75
    FONT_THICKNESS = 2

    SHOW_NO_FACE_MESSAGE = True

    SCORE_SMOOTHING_SECONDS = 0.65
    SCORE_REFRESH_SECONDS = 0.5

    FACE_MATCH_IOU = 0.25
    MAX_FRAME_GAP_SECONDS = 1.5

    def __init__(self):

        self._reset_scores()

    def _reset_scores(self):

        self._last_box = None

        self._last_frame_at = None

        self._last_display_at = None

        self._average_scores = None

        self._visible_prediction = None

    @staticmethod
    def validate(frame, boxes, predictions):

        if len(boxes) != len(predictions):

            raise ValueError(
                "Detection and prediction mismatch."
            )

        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
            or frame.dtype != np.uint8
        ):

            raise ValueError(
                "Expected a valid uint8 BGR frame."
            )

    @staticmethod
    def _iou(a, b):

        ax, ay, aw, ah = map(float, a)

        bx, by, bw, bh = map(float, b)

        intersection_width = max(
            0.0,
            min(ax + aw, bx + bw)
            - max(ax, bx)
        )

        intersection_height = max(
            0.0,
            min(ay + ah, by + bh)
            - max(ay, by)
        )

        intersection = (
            intersection_width
            * intersection_height
        )

        union = (
            aw * ah
            + bw * bh
            - intersection
        )

        return (
            intersection / union
            if union > 0
            else 0.0
        )

    def _stable_prediction(
        self,
        box,
        prediction
    ):

        now = time.monotonic()

        scores = np.asarray(
            prediction.scores,
            dtype=np.float64
        )

        if (
            scores.shape != (len(CLASS_NAMES),)
            or not np.isfinite(scores).all()
        ):

            self._reset_scores()

            return prediction

        scores = np.clip(
            scores,
            0.0,
            1.0
        )

        total = scores.sum()

        if total <= 0:

            self._reset_scores()

            return prediction

        scores = scores / total

        dt = (
            now - self._last_frame_at
            if self._last_frame_at is not None
            else 0.0
        )

        same_face = (
            self._last_box is not None

            and 0.0 <= dt <= self.MAX_FRAME_GAP_SECONDS

            and self._iou(
                self._last_box,
                box
            ) >= self.FACE_MATCH_IOU
        )

        if not same_face:

            self._reset_scores()

            self._average_scores = scores.copy()

        else:

            alpha = -math.expm1(
                -dt / self.SCORE_SMOOTHING_SECONDS
            )

            self._average_scores = (
                (1.0 - alpha)
                * self._average_scores

                + alpha * scores
            )

        self._last_box = tuple(box)

        self._last_frame_at = now

        if (
            self._visible_prediction is None

            or now - self._last_display_at
            >= self.SCORE_REFRESH_SECONDS
        ):

            winner = int(
                np.argmax(
                    self._average_scores
                )
            )

            self._visible_prediction = SimpleNamespace(

                class_index=winner,

                label=CLASS_NAMES[winner],

                score=float(
                    self._average_scores[winner]
                ),

                scores=tuple(
                    float(value)
                    for value in self._average_scores
                )
            )

            self._last_display_at = now

        return self._visible_prediction


    def draw_faces(
        self,
        frame,
        boxes,
        predictions,
        primary=None
    ):

        self.validate(
            frame,
            boxes,
            predictions
        )

        image = frame.copy()

        frame_height, frame_width = image.shape[:2]

        for box, prediction in zip(
            boxes,
            predictions
        ):

            x, y, w, h = map(int, box)

            x1 = max(0, x)

            y1 = max(0, y)

            x2 = min(
                frame_width - 1,
                x + w
            )

            y2 = min(
                frame_height - 1,
                y + h
            )

            if x2 <= x1 or y2 <= y1:

                continue


            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                self.BOX_COLOR,
                BOX_THICKNESS
            )

            score = float(
                prediction.score
            )

            if not math.isfinite(score):

                score = 0.0

            score = max(
                0.0,
                min(1.0, score)
            )

            label = (
                f"{prediction.label.capitalize()}: "
                f"{score * 100:.1f}%"
            )

            font_scale = self.FONT_SCALE

            text_size, baseline = cv2.getTextSize(
                label,
                self.FONT,
                font_scale,
                self.FONT_THICKNESS
            )

            if text_size[0] > frame_width - 8:

                font_scale *= (
                    (frame_width - 8)
                    / max(1, text_size[0])
                )

                text_size, baseline = cv2.getTextSize(
                    label,
                    self.FONT,
                    font_scale,
                    self.FONT_THICKNESS
                )

            text_x = max(
                0,
                min(
                    x1,
                    frame_width - text_size[0] - 2
                )
            )

            text_y = y1 - 10

            if text_y < text_size[1] + 2:

                text_y = (
                    y1 + text_size[1] + 6
                )

            text_y = min(
                text_y,
                frame_height - baseline - 2
            )

            cv2.putText(
                image,
                label,
                (text_x, text_y),
                self.FONT,
                font_scale,
                self.TEXT_COLOR,
                self.FONT_THICKNESS,
                cv2.LINE_AA
            )

        return image

    def fit_to_window(self, image):

        height, width = image.shape[:2]

        if (
            width == self.WIDTH
            and height == self.HEIGHT
        ):

            return image

        scale = min(
            self.WIDTH / width,
            self.HEIGHT / height
        )

        new_width = max(
            1,
            round(width * scale)
        )

        new_height = max(
            1,
            round(height * scale)
        )

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

        canvas = np.zeros(
            (
                self.HEIGHT,
                self.WIDTH,
                3
            ),
            dtype=np.uint8
        )

        x = (
            self.WIDTH - new_width
        ) // 2

        y = (
            self.HEIGHT - new_height
        ) // 2

        canvas[
            y:y + new_height,
            x:x + new_width
        ] = resized

        return canvas

    def render(
        self,
        frame,
        boxes,
        predictions,
        fps
    ):

        self.validate(
            frame,
            boxes,
            predictions
        )

        displayed_predictions = list(
            predictions
        )

        primary = None

        if not boxes:

            self._reset_scores()

        else:

            primary = max(
                range(len(boxes)),

                key=lambda i: (
                    boxes[i][2]
                    * boxes[i][3]
                )
            )

            displayed_predictions[primary] = (
                self._stable_prediction(
                    boxes[primary],
                    predictions[primary]
                )
            )

        image = self.draw_faces(

            frame,

            boxes,

            displayed_predictions,

            primary
        )

        image = self.fit_to_window(
            image
        )

        if not boxes and self.SHOW_NO_FACE_MESSAGE:

            cv2.putText(

                image,

                "No face detected",

                (15, 30),

                self.FONT,

                0.65,

                self.TEXT_COLOR,

                2,

                cv2.LINE_AA
            )

        return image