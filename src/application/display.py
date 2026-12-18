"""
Modern real-time FER2013 facial expression recognition dashboard.

Features:
- Live webcam interface
- Multiple-face bounding boxes
- Seven expression score bars
- Temporal prediction smoothing
- Stable prediction panel
- Automatic no-face reset
- Live FPS monitoring
"""

import math
import time

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.application.config import (
    BOX_THICKNESS,
    CLASS_NAMES,
    SHOW_FPS,
    SHOW_SCORES,
)


class ApplicationDisplay:


    WIDTH = 1024
    HEIGHT = 620

    VIDEO_X, VIDEO_Y = 36, 130
    VIDEO_W, VIDEO_H = 608, 414

    SCORE_SMOOTHING_SECONDS = 0.65
    SCORE_REFRESH_SECONDS = 0.5

    FACE_MATCH_IOU = 0.25
    MAX_FRAME_GAP_SECONDS = 1.5

    BG = "#F0F3F8"
    CARD = "#FFFFFF"
    BORDER = "#DCE3EC"

    TEXT = "#162337"
    MUTED = "#586B83"

    ACCENT = "#087F73"
    ACCENT_BG = "#E2F4F0"

    SECONDARY = "#577FC4"
    TRACK = "#E7EDF5"

    VIDEO_BG = "#111B2B"

    FACE_PRIMARY = "#64F4CD"
    FACE_SECONDARY = "#9ABEFF"

    WARNING = "#9B600D"
    WARNING_BG = "#FFF3DF"

    def __init__(self):

        self._base = self._background()

        self._reset_scores()

    @staticmethod
    @lru_cache(maxsize=32)
    def font(size, bold=False):

        names = (
            "C:/Windows/Fonts/segoeuib.ttf"
            if bold
            else "C:/Windows/Fonts/segoeui.ttf",

            "DejaVuSans-Bold.ttf"
            if bold
            else "DejaVuSans.ttf",
        )

        for name in names:

            try:

                return ImageFont.truetype(
                    name,
                    size
                )

            except OSError:

                pass

        return ImageFont.load_default(
            size=size
        )

    @classmethod
    def text(
        cls,
        draw,
        xy,
        value,
        size=14,
        color=None,
        bold=False,
        anchor="lm"
    ):

        draw.text(
            xy,
            str(value),
            font=cls.font(size, bold),
            fill=color or cls.TEXT,
            anchor=anchor
        )

    @staticmethod
    def rounded(
        draw,
        box,
        fill,
        radius=10,
        outline=None
    ):

        draw.rounded_rectangle(
            box,
            radius=radius,
            fill=fill,
            outline=outline,
            width=1
        )

    @staticmethod
    def to_image(frame):

        return Image.fromarray(
            np.ascontiguousarray(
                frame[..., ::-1]
            )
        )

    @staticmethod
    def to_bgr(image):

        return np.ascontiguousarray(
            np.asarray(image)[..., ::-1]
        )

    @staticmethod
    def score(value):

        value = float(value)

        return (
            min(1.0, max(0.0, value))
            if math.isfinite(value)
            else 0.0
        )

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
                "Expected a valid uint8 BGR camera frame."
            )

    def _reset_scores(self):

        self._last_box = None

        self._last_frame_at = None

        self._last_display_at = None

        self._average_scores = None

        self._visible_prediction = None

    @staticmethod
    def _iou(a, b):

        ax, ay, aw, ah = map(float, a)

        bx, by, bw, bh = map(float, b)

        overlap_width = max(
            0.0,
            min(ax + aw, bx + bw)
            - max(ax, bx)
        )

        overlap_height = max(
            0.0,
            min(ay + ah, by + bh)
            - max(ay, by)
        )

        overlap = (
            overlap_width
            * overlap_height
        )

        union = (
            max(0.0, aw * ah)
            + max(0.0, bw * bh)
            - overlap
        )

        return (
            overlap / union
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

        if total <= 0.0:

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

    def _background(self):

        image = Image.new(
            "RGB",
            (self.WIDTH, self.HEIGHT),
            self.BG
        )

        d = ImageDraw.Draw(image)

        self.rounded(
            d,
            (24, 21, 29, 65),
            self.ACCENT,
            3
        )

        self.text(
            d,
            (41, 34),
            "Facial Expression Recognition",
            25,
            bold=True
        )

        self.text(
            d,
            (42, 62),
            "FER2013  |  Real-time camera inference",
            13,
            self.MUTED
        )

        self.rounded(
            d,
            (898, 25, 1000, 59),
            self.ACCENT_BG,
            17
        )

        d.ellipse(
            (912, 37, 922, 47),
            fill=self.ACCENT
        )

        self.text(
            d,
            (931, 42),
            "LIVE",
            13,
            self.ACCENT,
            True
        )

        self.rounded(
            d,
            (24, 86, 656, 557),
            self.CARD,
            14,
            self.BORDER
        )

        self.text(
            d,
            (40, 108),
            "Live camera",
            17,
            bold=True
        )

        self.rounded(
            d,
            (36, 130, 643, 543),
            self.VIDEO_BG,
            9
        )

        self.rounded(
            d,
            (670, 86, 1000, 557),
            self.CARD,
            14,
            self.BORDER
        )

        self.text(
            d,
            (687, 107),
            "Top prediction",
            15,
            bold=True
        )

        if SHOW_SCORES:

            self.text(
                d,
                (687, 225),
                "Expression scores",
                14,
                bold=True
            )

        self.text(
            d,
            (687, 526),
            "Scores shown for the largest face.",
            12,
            self.MUTED
        )

        self.text(
            d,
            (687, 542),
            "Smoothed, uncalibrated scores.",
            12,
            self.MUTED
        )

        self.rounded(
            d,
            (24, 572, 1000, 606),
            self.CARD,
            8,
            self.BORDER
        )

        self.text(
            d,
            (39, 589),
            "Baseline CNN",
            13,
            bold=True
        )

        self.text(
            d,
            (160, 589),
            "CPU",
            12,
            self.MUTED
        )

        d.line(
            (206, 580, 206, 598),
            fill=self.BORDER
        )

        self.text(
            d,
            (983, 589),
            "Q / ESC  -  Exit",
            12,
            self.MUTED,
            anchor="rm"
        )

        return image


    def _annotate(
        self,
        frame,
        boxes,
        predictions,
        primary
    ):

        image = self.to_image(frame)

        d = ImageDraw.Draw(image)

        width, height = image.size

        font_size = max(
            11,
            min(17, round(width / 43))
        )

        thickness = max(
            1,
            int(BOX_THICKNESS)
        )

        for i, (box, prediction) in enumerate(
            zip(boxes, predictions)
        ):

            x, y, w, h = map(int, box)

            x0 = max(0, x)
            y0 = max(0, y)

            x1 = min(width - 1, x + w)
            y1 = min(height - 1, y + h)

            if x1 <= x0 or y1 <= y0:

                continue

            color = (
                self.FACE_PRIMARY
                if i == primary
                else self.FACE_SECONDARY
            )

            d.rectangle(
                (x0, y0, x1, y1),
                outline=color,
                width=thickness
            )

            label = (
                f"{prediction.label.capitalize()} "
                f"{self.score(prediction.score):.1%}"
            )

            label_w = min(
                width,
                math.ceil(
                    d.textlength(
                        label,
                        font=self.font(
                            font_size,
                            True
                        )
                    )
                ) + 14
            )

            label_h = font_size + 10

            left = max(
                0,
                min(x0, width - label_w)
            )

            top = max(
                0,
                min(
                    y0 - label_h - 2
                    if y0 >= label_h + 2
                    else y0,
                    height - label_h
                )
            )

            self.rounded(
                d,
                (
                    left,
                    top,
                    min(
                        width - 1,
                        left + label_w - 1
                    ),
                    min(
                        height - 1,
                        top + label_h - 1
                    )
                ),
                color,
                4
            )

            self.text(
                d,
                (
                    left + 7,
                    top + label_h // 2
                ),
                label,
                font_size,
                self.VIDEO_BG,
                True
            )

        return image

    def draw_faces(
        self,
        frame,
        boxes,
        predictions,
        primary
    ):

        self.validate(
            frame,
            boxes,
            predictions
        )

        return self.to_bgr(
            self._annotate(
                frame,
                boxes,
                predictions,
                primary
            )
        )

    def _paint_scores(
        self,
        d,
        prediction
    ):

        if not SHOW_SCORES:

            return

        for i, name in enumerate(CLASS_NAMES):

            y = 248 + i * 38

            value = (
                self.score(prediction.scores[i])
                if prediction is not None
                else 0.0
            )

            winner = (
                prediction is not None
                and prediction.class_index == i
            )

            color = (
                self.ACCENT
                if winner
                else self.SECONDARY
            )

            self.text(
                d,
                (687, y),
                name.capitalize(),
                13,
                self.ACCENT
                if winner
                else self.TEXT,
                winner
            )

            self.text(
                d,
                (982, y),
                f"{value:.1%}"
                if prediction is not None
                else "--",
                13,
                self.ACCENT
                if winner
                else self.MUTED,
                winner,
                "rm"
            )

            self.rounded(
                d,
                (
                    687,
                    y + 12,
                    982,
                    y + 20
                ),
                self.TRACK,
                4
            )

            filled = round(
                295 * value
            )

            if filled > 0:

                self.rounded(
                    d,
                    (
                        687,
                        y + 12,
                        687 + filled,
                        y + 20
                    ),
                    color,
                    min(4, filled // 2)
                )

    def draw_scores(
        self,
        canvas,
        prediction
    ):

        image = self.to_image(canvas)

        self._paint_scores(
            ImageDraw.Draw(image),
            prediction
        )

        canvas[...] = self.to_bgr(image)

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

        primary = (
            max(
                range(len(boxes)),
                key=lambda i: (
                    boxes[i][2] * boxes[i][3]
                )
            )
            if boxes
            else None
        )

        displayed_predictions = list(
            predictions
        )

        if primary is None:

            self._reset_scores()

            prediction = None

        else:

            prediction = self._stable_prediction(
                boxes[primary],
                predictions[primary]
            )

            displayed_predictions[primary] = (
                prediction
            )

        canvas = self._base.copy()

        d = ImageDraw.Draw(canvas)

        image = self._annotate(
            frame,
            boxes,
            displayed_predictions,
            primary
        )

        width, height = image.size

        scale = min(
            self.VIDEO_W / width,
            self.VIDEO_H / height
        )

        new_w = max(
            1,
            round(width * scale)
        )

        new_h = max(
            1,
            round(height * scale)
        )

        preview = image.resize(
            (new_w, new_h),
            Image.Resampling.BILINEAR
        )

        x = (
            self.VIDEO_X
            + (self.VIDEO_W - new_w) // 2
        )

        y = (
            self.VIDEO_Y
            + (self.VIDEO_H - new_h) // 2
        )

        canvas.paste(
            preview,
            (x, y)
        )

        self.text(
            d,
            (639, 108),
            f"{width} x {height}",
            12,
            self.MUTED,
            anchor="rm"
        )

        if prediction is None:

            self.rounded(
                d,
                (686, 124, 984, 205),
                self.WARNING_BG,
                9
            )

            self.text(
                d,
                (699, 152),
                "No face detected",
                21,
                self.WARNING,
                True
            )

            self.text(
                d,
                (699, 183),
                "Look toward the camera.",
                12,
                self.WARNING
            )

        else:

            self.rounded(
                d,
                (686, 124, 984, 205),
                self.ACCENT_BG,
                9
            )

            self.text(
                d,
                (699, 150),
                prediction.label.capitalize(),
                27,
                self.ACCENT,
                True
            )

            self.text(
                d,
                (972, 150),
                f"{self.score(prediction.score):.1%}",
                21,
                self.ACCENT,
                True,
                "rm"
            )

            self.text(
                d,
                (699, 183),
                "Highest smoothed score",
                12,
                self.ACCENT
            )

        self._paint_scores(
            d,
            prediction
        )

        self.text(
            d,
            (221, 589),
            f"Faces: {len(boxes)}",
            12,
            self.TEXT
        )

        if SHOW_FPS:

            fps = float(fps)

            fps = (
                max(0.0, fps)
                if math.isfinite(fps)
                else 0.0
            )

            d.line(
                (305, 580, 305, 598),
                fill=self.BORDER
            )

            self.text(
                d,
                (321, 589),
                f"FPS: {fps:.1f}",
                12,
                self.ACCENT,
                True
            )

        return self.to_bgr(canvas)