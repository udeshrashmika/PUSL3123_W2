"""Render the live facial expression application interface."""

import cv2
import numpy as np

from src.application.config import (
    CLASS_NAMES,
    SHOW_FPS,
    SHOW_SCORES,
    BOX_THICKNESS,
)


class ApplicationDisplay:
    """Draw camera frames and classifier scores."""

    WIDTH = 1024
    HEIGHT = 620

    VIDEO_X = 20
    VIDEO_Y = 75
    VIDEO_W = 640
    VIDEO_H = 480

    BACKGROUND = (34, 23, 16)
    PANEL = (57, 41, 29)
    HEADER = (51, 36, 25)
    WHITE = (245, 241, 237)
    MUTED = (190, 165, 142)
    GREEN = (166, 222, 57)
    BLUE = (230, 156, 99)
    TRACK = (88, 66, 48)
    WARNING = (65, 183, 255)

    FONT = cv2.FONT_HERSHEY_SIMPLEX

    @classmethod
    def text(
        cls,
        canvas,
        message,
        x,
        y,
        scale=0.55,
        color=None,
        thickness=1,
    ):
        """Draw antialiased text."""

        if color is None:
            color = cls.WHITE

        cv2.putText(
            canvas,
            str(message),
            (int(x), int(y)),
            cls.FONT,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def draw_faces(self, frame, boxes, predictions, primary):
        """Annotate detected faces on a copy of the camera frame."""

        image = frame.copy()

        for index, (box, prediction) in enumerate(
            zip(boxes, predictions)
        ):

            x, y, w, h = box

            color = self.GREEN if index == primary else self.BLUE

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                BOX_THICKNESS,
            )

            label = (
                f"{prediction.label.capitalize()} "
                f"{prediction.score * 100:.1f}%"
            )

            size = cv2.getTextSize(
                label,
                self.FONT,
                0.55,
                1,
            )[0]

            left = max(
                0,
                min(x, image.shape[1] - size[0] - 12),
            )

            bottom = max(26, y)

            cv2.rectangle(
                image,
                (left, bottom - 26),
                (left + size[0] + 12, bottom),
                color,
                -1,
            )

            self.text(
                image,
                label,
                left + 6,
                bottom - 7,
                0.55,
                self.BACKGROUND,
            )

        return image

    def draw_scores(self, canvas, prediction):
        """Render all seven softmax model scores."""

        self.text(
            canvas,
            "EXPRESSION SCORES",
            701,
            220,
            0.52,
            self.MUTED,
        )

        for index, name in enumerate(CLASS_NAMES):

            y = 252 + index * 39

            score = (
                prediction.scores[index]
                if prediction is not None
                else 0.0
            )

            color = (
                self.GREEN
                if prediction is not None
                and prediction.class_index == index
                else self.BLUE
            )

            self.text(
                canvas,
                name.capitalize(),
                701,
                y,
                0.48,
            )

            cv2.rectangle(
                canvas,
                (783, y - 10),
                (913, y),
                self.TRACK,
                -1,
            )

            bar_width = int(130 * max(0.0, min(1.0, score)))

            if bar_width > 0:

                cv2.rectangle(
                    canvas,
                    (783, y - 10),
                    (783 + bar_width, y),
                    color,
                    -1,
                )

            value = (
                f"{score * 100:.1f}%"
                if prediction is not None
                else "--"
            )

            self.text(
                canvas,
                value,
                924,
                y,
                0.45,
            )

    def render(self, frame, boxes, predictions, fps):
        """Build one complete application screen."""

        if len(boxes) != len(predictions):
            raise ValueError("Detection and prediction mismatch.")

        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("Expected a valid BGR camera frame.")

        canvas = np.full(
            (self.HEIGHT, self.WIDTH, 3),
            self.BACKGROUND,
            dtype=np.uint8,
        )

        cv2.rectangle(
            canvas,
            (0, 0),
            (self.WIDTH - 1, 57),
            self.HEADER,
            -1,
        )

        cv2.circle(
            canvas,
            (30, 29),
            7,
            self.GREEN,
            -1,
        )

        self.text(
            canvas,
            "Facial Expression Recognition",
            50,
            37,
            0.78,
            self.WHITE,
            2,
        )

        self.text(
            canvas,
            "LIVE",
            935,
            36,
            0.58,
            self.GREEN,
            2,
        )

        primary = None
        prediction = None

        if boxes:

            primary = max(
                range(len(boxes)),
                key=lambda i: boxes[i][2] * boxes[i][3],
            )

            prediction = predictions[primary]

        annotated = self.draw_faces(
            frame,
            boxes,
            predictions,
            primary,
        )

        height, width = annotated.shape[:2]

        scale = min(
            self.VIDEO_W / width,
            self.VIDEO_H / height,
        )

        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))

        preview = cv2.resize(
            annotated,
            (new_w, new_h),
        )

        x = self.VIDEO_X + (self.VIDEO_W - new_w) // 2
        y = self.VIDEO_Y + (self.VIDEO_H - new_h) // 2

        canvas[y:y + new_h, x:x + new_w] = preview

        if SHOW_FPS:

            cv2.rectangle(
                canvas,
                (30, 510),
                (177, 544),
                self.HEADER,
                -1,
            )

            self.text(
                canvas,
                f"FPS: {fps:.1f}",
                41,
                534,
                0.58,
                self.GREEN,
                2,
            )

        cv2.rectangle(
            canvas,
            (680, 75),
            (1004, 555),
            self.PANEL,
            -1,
        )

        self.text(
            canvas,
            "TOP PREDICTION",
            701,
            106,
            0.52,
            self.MUTED,
        )

        if prediction is None:

            self.text(
                canvas,
                "No face detected",
                701,
                151,
                0.65,
                self.WARNING,
                2,
            )

        else:

            self.text(
                canvas,
                prediction.label.capitalize(),
                701,
                151,
                0.85,
                self.GREEN,
                2,
            )

            self.text(
                canvas,
                f"{prediction.score * 100:.1f}%",
                701,
                181,
                0.65,
                self.WHITE,
                2,
            )

        cv2.line(
            canvas,
            (701, 195),
            (982, 195),
            self.TRACK,
            1,
        )

        if SHOW_SCORES:
            self.draw_scores(canvas, prediction)

        self.text(
            canvas,
            "Scores refer to the largest face.",
            701,
            519,
            0.43,
            self.MUTED,
        )

        self.text(
            canvas,
            "Model scores are estimates.",
            701,
            540,
            0.43,
            self.MUTED,
        )

        cv2.rectangle(
            canvas,
            (20, 570),
            (1004, 608),
            self.HEADER,
            -1,
        )

        self.text(
            canvas,
            f"Baseline CNN   |   CPU   |   Faces: {len(boxes)}",
            35,
            595,
            0.51,
            self.WHITE,
        )

        self.text(
            canvas,
            "Q / ESC: Exit",
            860,
            595,
            0.5,
            self.MUTED,
        )

        return canvas
