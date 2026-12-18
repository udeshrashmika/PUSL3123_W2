"""Measure real-time facial expression application performance."""

import json
import platform
import time

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.application.config import RESULTS_DIR
from src.application.webcam import Webcam
from src.application.face_detector import FaceDetector
from src.application.emotion_predictor import EmotionPredictor
from src.application.display import ApplicationDisplay


DURATION_SECONDS = 60
WARMUP_SECONDS = 5


def save_graph(x, y, title, ylabel, filename, color):
    """Save a time-series performance graph."""

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        x,
        y,
        color=color,
        linewidth=1.6,
    )

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Elapsed time (seconds)")
    ax.set_ylabel(ylabel)

    ax.grid(alpha=0.25)
    ax.set_ylim(bottom=0)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", filename)


def save_reports(records, duration, resolution, cpu_name):
    """Save measured performance data and graphs."""

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError("No benchmark measurements collected.")

    detected = df[df["faces"] > 0]

    if detected.empty:
        raise RuntimeError("No face predictions recorded.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        RESULTS_DIR / "performance_metrics.csv",
        index=False,
    )

    print("Saved: performance_metrics.csv")

    summary = {
        "model": "baseline",
        "selected_epoch": 11,
        "device": "cpu",
        "cpu": cpu_name,
        "cpu_threads": torch.get_num_threads(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "opencv_version": cv2.__version__,
        "camera_resolution": resolution,
        "warmup_seconds": WARMUP_SECONDS,
        "target_duration_seconds": DURATION_SECONDS,
        "duration_seconds": round(duration, 4),
        "frames_processed": int(len(df)),
        "frames_with_faces": int(len(detected)),
        "frames_without_faces": int(len(df) - len(detected)),
        "total_predictions": int(df["faces"].sum()),
        "maximum_faces": int(df["faces"].max()),
        "average_fps": round(len(df) / duration, 4),
        "face_detection_frame_percentage": round(
            100 * len(detected) / len(df), 4
        ),
        "average_frame_ms": round(
            float(df["frame_ms"].mean()), 4
        ),
        "average_capture_ms": round(
            float(df["capture_ms"].mean()), 4
        ),
        "average_detection_ms": round(
            float(df["detection_ms"].mean()), 4
        ),
        "average_prediction_batch_ms": round(
            float(detected["prediction_ms"].mean()), 4
        ),
        "median_prediction_batch_ms": round(
            float(detected["prediction_ms"].median()), 4
        ),
        "p95_prediction_batch_ms": round(
            float(detected["prediction_ms"].quantile(0.95)), 4
        ),
        "average_render_ms": round(
            float(df["render_ms"].mean()), 4
        ),
        "average_display_ms": round(
            float(df["display_ms"].mean()), 4
        ),
        "model_retrained": False,
        "images_saved": False,
        "video_recorded": False,
        "test_dataset_accessed": False,
        "classification_accuracy_measured": False,
    }

    with (RESULTS_DIR / "benchmark_summary.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("Saved: benchmark_summary.json")

    rolling_fps = (
        1000 / df["frame_ms"].rolling(
            window=15,
            min_periods=1,
        ).mean()
    )

    save_graph(
        df["elapsed_seconds"],
        rolling_fps,
        "Real-Time Application Frame Rate",
        "FPS (15-frame rolling average)",
        "fps_over_time.png",
        "#2563EB",
    )

    save_graph(
        detected["elapsed_seconds"],
        detected["prediction_ms"],
        "Facial Expression Prediction Latency",
        "Prediction batch latency (ms)",
        "inference_latency.png",
        "#059669",
    )

    categories = [
        "Capture",
        "Detection",
        "Prediction",
        "Rendering",
        "Display",
    ]

    values = [
        df["capture_ms"].mean(),
        df["detection_ms"].mean(),
        df["prediction_ms"].mean(),
        df["render_ms"].mean(),
        df["display_ms"].mean(),
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        categories,
        values,
        color=[
            "#64748B",
            "#2563EB",
            "#059669",
            "#D97706",
            "#7C3AED",
        ],
    )

    ax.bar_label(bars, fmt="%.2f", padding=4)

    ax.set_title(
        "Average Processing Time per Frame",
        fontsize=15,
        fontweight="bold",
    )

    ax.set_ylabel("Time (milliseconds)")
    ax.set_ylim(0, max(values) * 1.25 + 0.1)

    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "processing_time_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved: processing_time_comparison.png")

    return summary


def main():

    import os

    print("=" * 65)
    print("MEMBER 4 - APPLICATION PERFORMANCE BENCHMARK")
    print("=" * 65)

    expected_outputs = [
        "benchmark_summary.json",
        "performance_metrics.csv",
        "fps_over_time.png",
        "inference_latency.png",
        "processing_time_comparison.png",
    ]

    for filename in expected_outputs:

        if (RESULTS_DIR / filename).exists():
            raise FileExistsError(
                f"Existing benchmark protected: {filename}"
            )

    camera = Webcam()
    detector = FaceDetector()
    predictor = EmotionPredictor()
    display = ApplicationDisplay()

    cpu_name = os.environ.get(
        "MEMBER4_CPU_NAME",
        platform.processor(),
    )

    records = []

    window = "Member 4 - Performance Benchmark"

    print("CPU:", cpu_name)
    print("Warm-up: 5 seconds")
    print("Benchmark: 60 seconds")
    print("Keep your face visible during the benchmark.")

    try:

        with camera:

            first = camera.read()

            resolution = [
                int(first.shape[1]),
                int(first.shape[0]),
            ]

            cv2.namedWindow(window, cv2.WINDOW_NORMAL)

            cv2.resizeWindow(
                window,
                display.WIDTH,
                display.HEIGHT,
            )

            warmup_start = time.perf_counter()

            start = None
            fps = 0.0

            while True:

                frame_start = time.perf_counter()

                warmup = (
                    frame_start - warmup_start
                    < WARMUP_SECONDS
                )

                if not warmup and start is None:

                    start = frame_start

                    print("Benchmark measurements started.")

                if start is not None:

                    if frame_start - start >= DURATION_SECONDS:
                        break

                frame = camera.read()

                frame = cv2.flip(frame, 1)

                capture_end = time.perf_counter()

                gray = detector.to_grayscale(frame)

                boxes = detector.detect(gray)

                detection_end = time.perf_counter()

                predictions = []

                if boxes:

                    crops = [
                        detector.crop_face(gray, box)
                        for box in boxes
                    ]

                    predictions = predictor.predict_batch(crops)

                prediction_end = time.perf_counter()

                screen = display.render(
                    frame,
                    boxes,
                    predictions,
                    fps,
                )

                if warmup:

                    message = "WARM-UP"

                else:

                    remaining = max(
                        0,
                        DURATION_SECONDS - (frame_start - start),
                    )

                    message = f"Benchmark: {remaining:.0f}s"

                cv2.putText(
                    screen,
                    message,
                    (680, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (80, 210, 255),
                    2,
                    cv2.LINE_AA,
                )

                render_end = time.perf_counter()

                cv2.imshow(window, screen)

                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("q"), ord("Q")):
                    print("Benchmark cancelled.")
                    return

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    print("Benchmark window closed.")
                    return

                frame_end = time.perf_counter()

                frame_ms = (
                    frame_end - frame_start
                ) * 1000

                current_fps = 1000 / frame_ms

                fps = (
                    current_fps if fps == 0
                    else 0.9 * fps + 0.1 * current_fps
                )

                if not warmup:

                    records.append({
                        "frame": len(records) + 1,
                        "elapsed_seconds": frame_end - start,
                        "faces": len(boxes),
                        "capture_ms": (
                            capture_end - frame_start
                        ) * 1000,
                        "detection_ms": (
                            detection_end - capture_end
                        ) * 1000,
                        "prediction_ms": (
                            (prediction_end - detection_end) * 1000
                            if boxes else 0.0
                        ),
                        "render_ms": (
                            render_end - prediction_end
                        ) * 1000,
                        "display_ms": (
                            frame_end - render_end
                        ) * 1000,
                        "frame_ms": frame_ms,
                    })

            duration = time.perf_counter() - start

    finally:

        camera.release()
        cv2.destroyAllWindows()

    summary = save_reports(
        records,
        duration,
        resolution,
        cpu_name,
    )

    print("\n===== BENCHMARK RESULTS =====")

    print(json.dumps(summary, indent=4))

    for filename in expected_outputs:

        path = RESULTS_DIR / filename

        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Invalid output: {filename}")

        print("VERIFIED:", filename)

    assert not camera.is_open()

    print("\n" + "=" * 65)
    print("MEMBER 4 PERFORMANCE BENCHMARK COMPLETED")
    print("Reports generated: 5")
    print("Camera released: YES")
    print("Images saved: NO")
    print("Video recorded: NO")
    print("Model retrained: NO")
    print("Test dataset accessed: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
