"""Run the real-time facial expression classification application."""

import time

import cv2

from src.application.config import (
    WINDOW_TITLE,
    QUIT_KEY,
    DEVICE,
    MODEL_NAME,
)

from src.application.webcam import Webcam
from src.application.face_detector import FaceDetector
from src.application.emotion_predictor import EmotionPredictor
from src.application.display import ApplicationDisplay


def run_application():
    """Capture, detect, classify and display live camera frames."""

    print("=" * 65)
    print("FER2013 - FACIAL EXPRESSION RECOGNITION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)

    detector = FaceDetector()
    predictor = EmotionPredictor()
    display = ApplicationDisplay()
    camera = Webcam()

    print("Trained model loaded successfully.")
    print("Face detector initialized.")
    print("Press Q or ESC to exit.")

    frames = 0
    face_frames = 0
    predictions_count = 0
    maximum_faces = 0
    prediction_time = 0.0
    fps = 0.0
    start = None

    try:

        with camera:

            camera.read()

            cv2.namedWindow(
                WINDOW_TITLE,
                cv2.WINDOW_NORMAL,
            )

            cv2.resizeWindow(
                WINDOW_TITLE,
                display.WIDTH,
                display.HEIGHT,
            )

            start = time.perf_counter()
            previous = start

            while True:

                frame = camera.read()

                frame = cv2.flip(frame, 1)

                gray = detector.to_grayscale(frame)

                boxes = detector.detect(gray)

                results = []

                if boxes:

                    face_frames += 1

                    crops = [
                        detector.crop_face(gray, box)
                        for box in boxes
                    ]

                    inference_start = time.perf_counter()

                    results = predictor.predict_batch(crops)

                    prediction_time += (
                        time.perf_counter() - inference_start
                    )

                    predictions_count += len(results)

                maximum_faces = max(
                    maximum_faces,
                    len(boxes),
                )

                now = time.perf_counter()

                interval = now - previous
                previous = now

                if interval > 0:

                    current_fps = 1.0 / interval

                    fps = (
                        current_fps
                        if frames == 0
                        else 0.9 * fps + 0.1 * current_fps
                    )

                screen = display.render(
                    frame,
                    boxes,
                    results,
                    fps,
                )

                cv2.imshow(WINDOW_TITLE, screen)

                frames += 1

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord(QUIT_KEY),
                    ord(QUIT_KEY.upper()),
                    27,
                ):
                    break

                if cv2.getWindowProperty(
                    WINDOW_TITLE,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    break

    except KeyboardInterrupt:

        print("Application interrupted by user.")

    finally:

        duration = (
            time.perf_counter() - start
            if start is not None
            else 0.0
        )

        camera.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 65)
    print("APPLICATION SESSION SUMMARY")
    print("=" * 65)

    print("Frames processed:", frames)
    print("Frames with faces:", face_frames)
    print("Total predictions:", predictions_count)
    print("Maximum faces:", maximum_faces)
    print("Duration:", round(duration, 2), "seconds")

    if duration > 0:
        print("Average FPS:", round(frames / duration, 2))

    if face_frames > 0:

        print(
            "Average prediction batch time:",
            round(prediction_time * 1000 / face_frames, 3),
            "ms",
        )

    print("Camera released:", not camera.is_open())
    print("Images saved: NO")
    print("Video recorded: NO")
    print("Model retrained: NO")
    print("Application closed.")
    print("=" * 65)


if __name__ == "__main__":
    run_application()
