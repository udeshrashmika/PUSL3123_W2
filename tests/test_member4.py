"""Regression tests for the Member 4 real-time application."""

import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.application import config
from src.application.webcam import Webcam
from src.application.face_detector import FaceDetector
from src.application.display import ApplicationDisplay
from src.application.emotion_predictor import EmotionPredictor
from src.application.model_loader import (
    load_model,
    verify_checkpoint,
    calculate_sha256,
)


class Member4Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        print("\nTesting Member 4 application")
        print("Device:", config.DEVICE)

        cls.model = load_model()

        cls.predictor = EmotionPredictor(
            model=cls.model
        )

        cls.detector = FaceDetector()
        cls.display = ApplicationDisplay()

        cls.frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8,
        )

        rng = np.random.default_rng(42)

        cls.face = rng.integers(
            0,
            256,
            size=(120, 120),
            dtype=np.uint8,
        )

    def test_01_application_configuration(self):

        self.assertEqual(config.NUM_CLASSES, 7)
        self.assertEqual(config.IMAGE_SIZE, 48)
        self.assertEqual(config.INPUT_CHANNELS, 1)
        self.assertEqual(config.DEVICE, "cpu")
        self.assertEqual(config.SELECTED_EPOCH, 11)

    def test_02_class_mapping(self):

        expected = (
            "angry",
            "disgust",
            "fear",
            "happy",
            "neutral",
            "sad",
            "surprise",
        )

        self.assertEqual(config.CLASS_NAMES, expected)

    def test_03_checkpoint_integrity(self):

        verify_checkpoint()

        actual = calculate_sha256(
            config.CHECKPOINT_PATH
        )

        self.assertEqual(
            actual,
            config.CHECKPOINT_SHA256,
        )

    def test_04_invalid_checkpoint_rejection(self):

        with tempfile.TemporaryDirectory() as folder:

            path = Path(folder) / "invalid.pth"

            with self.assertRaises(FileNotFoundError):
                verify_checkpoint(path)

            path.write_bytes(b"invalid checkpoint")

            with self.assertRaises(ValueError):
                verify_checkpoint(path)

    def test_05_model_architecture(self):

        total = sum(
            p.numel()
            for p in self.model.parameters()
        )

        self.assertEqual(total, 1199495)

        self.assertFalse(self.model.training)

        self.assertTrue(
            all(
                not p.requires_grad
                for p in self.model.parameters()
            )
        )

    def test_06_cpu_inference(self):

        sample = torch.zeros(1, 1, 48, 48)

        with torch.inference_mode():
            output = self.model(sample)

        self.assertEqual(
            tuple(output.shape),
            (1, 7),
        )

        self.assertTrue(
            torch.isfinite(output).all().item()
        )

        self.assertEqual(output.device.type, "cpu")

    def test_07_face_detector(self):

        self.assertFalse(
            self.detector.detector.empty()
        )

        faces = self.detector.detect(self.frame)

        self.assertEqual(faces, [])

    def test_08_face_cropping(self):

        crop = self.detector.crop_face(
            self.frame,
            (100, 100, 120, 120),
        )

        self.assertEqual(crop.shape, (120, 120))

        boundary = self.detector.crop_face(
            self.frame,
            (-10, -10, 60, 60),
        )

        self.assertEqual(boundary.shape, (50, 50))

        with self.assertRaises(ValueError):

            self.detector.crop_face(
                self.frame,
                (900, 900, 40, 40),
            )

    def test_09_preprocessing(self):

        tensor = self.predictor.preprocess(
            self.face
        )

        self.assertEqual(
            tuple(tensor.shape),
            (1, 48, 48),
        )

        self.assertEqual(
            tensor.dtype,
            torch.float32,
        )

        self.assertGreaterEqual(
            tensor.min().item(),
            -1.0,
        )

        self.assertLessEqual(
            tensor.max().item(),
            1.0,
        )

    def test_10_expression_prediction(self):

        result = self.predictor.predict(self.face)

        self.assertIn(
            result.label,
            config.CLASS_NAMES,
        )

        self.assertEqual(len(result.scores), 7)

        self.assertAlmostEqual(
            sum(result.scores),
            1.0,
            places=5,
        )

        self.assertAlmostEqual(
            result.score,
            max(result.scores),
            places=6,
        )

        self.assertEqual(
            result.label,
            config.CLASS_NAMES[result.class_index],
        )

    def test_11_multiple_face_prediction(self):

        results = self.predictor.predict_batch(
            [self.face, self.face, self.face]
        )

        self.assertEqual(len(results), 3)

        np.testing.assert_allclose(
            results[0].scores,
            results[1].scores,
            atol=1e-5,
        )

        self.assertEqual(
            self.predictor.predict_batch([]),
            [],
        )

    def test_12_invalid_input_rejection(self):

        with self.assertRaises(TypeError):
            self.predictor.predict(None)

        with self.assertRaises(ValueError):

            self.predictor.predict(
                np.zeros(
                    (48, 48, 3),
                    dtype=np.uint8,
                )
            )

        with self.assertRaises(ValueError):

            self.predictor.predict(
                np.array([], dtype=np.uint8)
            )

    def test_13_repeatable_predictions(self):

        first = self.predictor.predict(self.face)

        second = self.predictor.predict(self.face)

        np.testing.assert_allclose(
            first.scores,
            second.scores,
            atol=1e-6,
        )

        self.assertTrue(
            all(
                p.grad is None
                for p in self.model.parameters()
            )
        )

    @patch("src.application.webcam.cv2.VideoCapture")
    def test_14_webcam_resource_management(self, capture):

        mock_camera = capture.return_value

        mock_camera.isOpened.return_value = True

        mock_camera.read.return_value = (
            True,
            self.frame.copy(),
        )

        camera = Webcam()

        with camera:

            frame = camera.read()

            self.assertEqual(
                frame.shape,
                (480, 640, 3),
            )

        mock_camera.release.assert_called_once()

        self.assertFalse(camera.is_open())

    @patch("src.application.webcam.cv2.VideoCapture")
    def test_15_camera_failure_handling(self, capture):

        mock_camera = capture.return_value

        mock_camera.isOpened.return_value = False

        camera = Webcam()

        with self.assertRaises(RuntimeError):
            camera.open()

        mock_camera.release.assert_called_once()

    def test_16_graphical_interface(self):

        original = self.frame.copy()

        output = self.display.render(
            self.frame,
            [],
            [],
            15.0,
        )

        self.assertEqual(
            output.shape,
            (620, 1024, 3),
        )

        self.assertEqual(
            output.dtype,
            np.uint8,
        )

        np.testing.assert_array_equal(
            self.frame,
            original,
        )

    def test_17_prediction_display(self):

        prediction = self.predictor.predict(
            self.face
        )

        output = self.display.render(
            self.frame,
            [(100, 100, 120, 120)],
            [prediction],
            13.2,
        )

        self.assertEqual(
            output.shape,
            (620, 1024, 3),
        )

        with self.assertRaises(ValueError):

            self.display.render(
                self.frame,
                [(100, 100, 120, 120)],
                [],
                13.2,
            )

    def test_18_benchmark_files(self):

        files = [
            "benchmark_summary.json",
            "performance_metrics.csv",
            "fps_over_time.png",
            "inference_latency.png",
            "processing_time_comparison.png",
        ]

        for filename in files:

            path = config.RESULTS_DIR / filename

            self.assertTrue(
                path.is_file(),
                f"Missing: {filename}",
            )

            self.assertGreater(
                path.stat().st_size,
                0,
            )

    def test_19_benchmark_consistency(self):

        folder = config.RESULTS_DIR

        summary = json.loads(
            (folder / "benchmark_summary.json")
            .read_text(encoding="utf-8")
        )

        df = pd.read_csv(
            folder / "performance_metrics.csv"
        )

        self.assertEqual(
            len(df),
            summary["frames_processed"],
        )

        self.assertEqual(
            int((df["faces"] > 0).sum()),
            summary["frames_with_faces"],
        )

        self.assertEqual(
            int(df["faces"].sum()),
            summary["total_predictions"],
        )

        self.assertEqual(
            int(df["faces"].max()),
            summary["maximum_faces"],
        )

        self.assertGreaterEqual(
            summary["duration_seconds"],
            60,
        )

        self.assertAlmostEqual(
            len(df) / summary["duration_seconds"],
            summary["average_fps"],
            delta=0.001,
        )

        self.assertTrue(
            (df["frame_ms"] > 0).all()
        )

        detected = df[df["faces"] > 0]

        self.assertAlmostEqual(
            detected["prediction_ms"].mean(),
            summary["average_prediction_batch_ms"],
            delta=0.001,
        )

    def test_20_research_record_integrity(self):

        summary = json.loads(
            (
                config.RESULTS_DIR
                / "benchmark_summary.json"
            ).read_text(encoding="utf-8")
        )

        self.assertEqual(
            summary["model"],
            "baseline",
        )

        self.assertEqual(
            summary["selected_epoch"],
            11,
        )

        self.assertFalse(summary["model_retrained"])
        self.assertFalse(summary["images_saved"])
        self.assertFalse(summary["video_recorded"])
        self.assertFalse(summary["test_dataset_accessed"])

        self.assertFalse(
            summary["classification_accuracy_measured"]
        )

        verify_checkpoint()


if __name__ == "__main__":
    unittest.main(verbosity=2)
