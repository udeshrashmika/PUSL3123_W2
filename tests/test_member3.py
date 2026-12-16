"""Regression tests for Member 3 experimental contributions."""

import json
import hashlib
import unittest

from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image

from src.training.config import (
    CONFIG,
    CLASS_NAMES,
    PROJECT_ROOT,
    RESULTS_DIR,
    CHECKPOINT_DIR
)

from src.training.engine import set_seed
from src.training.train import get_manifest_hashes

from src.data.preprocessing import get_preprocessing

from src.data.augmentation import (
    get_training_augmentation,
    get_augmentation_details
)

from src.training.class_weights import (
    get_training_class_counts,
    get_class_weights,
    calculate_class_weights,
    build_weighted_criterion
)

from src.training.run_experiment import (
    EXPERIMENTS,
    prepare_training_components,
    get_experiment_details
)

from src.training.compare_models import (
    MODELS,
    audit_model
)

from src.data.test_dataset import (
    FERTestDataset,
    EXPECTED_TEST_COUNTS,
    get_test_dataloader
)

from src.training.evaluate_test import load_selected_model


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


class Member3Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.comparison_path = (
            RESULTS_DIR
            / "comparison/final/comparison_summary.json"
        )

        cls.selection_path = (
            RESULTS_DIR
            / "selection/final_model.json"
        )

        cls.test_summary_path = (
            RESULTS_DIR
            / "test/evaluation_summary.json"
        )

        cls.comparison = load_json(cls.comparison_path)
        cls.selection = load_json(cls.selection_path)
        cls.test_summary = load_json(cls.test_summary_path)

    def setUp(self):

        set_seed(CONFIG.random_seed)

    def test_01_augmentation(self):

        pixels = np.tile(
            np.arange(48, dtype=np.uint8) * 5,
            (48, 1)
        )

        image = Image.fromarray(pixels)

        transform = get_training_augmentation()

        torch.manual_seed(42)
        first = transform(image)

        torch.manual_seed(42)
        second = transform(image)

        self.assertEqual(
            tuple(first.shape),
            (1, 48, 48)
        )

        self.assertEqual(first.dtype, torch.float32)

        self.assertTrue(
            torch.isfinite(first).all().item()
        )

        self.assertTrue(
            torch.equal(first, second)
        )

        outputs = [
            transform(image)
            for _ in range(5)
        ]

        self.assertTrue(
            any(
                not torch.equal(outputs[0], other)
                for other in outputs[1:]
            )
        )

        self.assertTrue(
            get_augmentation_details()["training_only"]
        )

    def test_02_class_weights(self):

        counts = get_training_class_counts()

        self.assertEqual(
            counts,
            [3196, 349, 3277, 5772, 3972, 3864, 2537]
        )

        weights = get_class_weights()

        self.assertEqual(tuple(weights.shape), (7,))

        self.assertTrue(
            torch.isfinite(weights).all().item()
        )

        expected = torch.tensor([
            22967 / (7 * count)
            for count in counts
        ])

        self.assertTrue(
            torch.allclose(weights, expected)
        )

        self.assertEqual(weights.argmax().item(), 1)

        self.assertEqual(weights.argmin().item(), 3)

        with self.assertRaises(ValueError):

            calculate_class_weights([0] * 7)

        criterion = build_weighted_criterion()

        logits = torch.randn(
            8, 7,
            requires_grad=True
        )

        labels = torch.arange(8) % 7

        loss = criterion(logits, labels)

        loss.backward()

        self.assertTrue(
            torch.isfinite(logits.grad).all().item()
        )

    def test_03_experiment_isolation(self):

        self.assertEqual(
            set(EXPERIMENTS),
            {
                "dropout",
                "batchnorm",
                "augmentation",
                "class_weighted"
            }
        )

        device = torch.device("cpu")

        for name in ("augmentation", "class_weighted"):

            with self.subTest(model=name):

                experiment = EXPERIMENTS[name]

                train_loader, val_loader, criterion = (
                    prepare_training_components(
                        experiment,
                        device
                    )
                )

                self.assertEqual(
                    len(train_loader.dataset),
                    22967
                )

                self.assertEqual(
                    len(val_loader.dataset),
                    5742
                )

                self.assertEqual(
                    repr(val_loader.dataset.transform),
                    repr(get_preprocessing())
                )

                self.assertIsInstance(
                    criterion,
                    nn.CrossEntropyLoss
                )

                if name == "augmentation":

                    self.assertIsNone(criterion.weight)

                    self.assertTrue(
                        any(
                            type(item).__name__ == "RandomAffine"
                            for item in
                            train_loader.dataset.transform.transforms
                        )
                    )

                else:

                    self.assertIsNotNone(criterion.weight)

                    self.assertEqual(
                        repr(train_loader.dataset.transform),
                        repr(get_preprocessing())
                    )

                self.assertTrue(
                    get_experiment_details(
                        experiment
                    )["training_only"]
                )

    def test_04_five_model_results(self):

        self.assertEqual(
            self.comparison["models_verified"],
            list(MODELS)
        )

        hashes = get_manifest_hashes()

        for name in MODELS:

            with self.subTest(model=name):

                row, per_class, history = audit_model(
                    name,
                    self.comparison["expected_checkpoint_sha256"],
                    hashes
                )

                self.assertEqual(len(history), 20)
                self.assertEqual(len(per_class), 7)

                self.assertEqual(
                    row["validation_images"],
                    5742
                )

    def test_05_frozen_selection(self):

        selection = self.selection

        self.assertTrue(selection["selection_frozen"])

        self.assertEqual(
            selection["selected_model"],
            "baseline"
        )

        self.assertEqual(
            selection["selected_epoch"],
            11
        )

        self.assertEqual(
            selection["selection_metric"],
            "validation_macro_f1"
        )

        self.assertEqual(
            sha256(self.comparison_path),
            selection["comparison_summary_sha256"]
        )

        self.assertEqual(
            get_manifest_hashes(),
            selection["manifest_sha256"]
        )

        scores = [
            item["validation_metrics"]["macro_f1"]
            for item in selection["candidate_ranking"]
        ]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True)
        )

        self.assertEqual(
            selection["selection_metric_value"],
            max(scores)
        )

    def test_06_selected_checkpoint_loading(self):

        model, selection, checkpoint_path = (
            load_selected_model(torch.device("cpu"))
        )

        self.assertEqual(
            sha256(checkpoint_path),
            selection["expected_checkpoint_sha256"]
        )

        self.assertFalse(model.training)

        with torch.inference_mode():

            output = model(
                torch.zeros(1, 1, 48, 48)
            )

        self.assertEqual(
            tuple(output.shape),
            (1, 7)
        )

        self.assertTrue(
            torch.isfinite(output).all().item()
        )

    def test_07_test_dataset_inventory(self):

        dataset = FERTestDataset()

        self.assertEqual(len(dataset), 7178)

        self.assertEqual(
            dataset.class_counts,
            EXPECTED_TEST_COUNTS
        )

        self.assertEqual(
            dataset.get_inventory_sha256(),
            self.test_summary["test_inventory_sha256"]
        )

        loader = get_test_dataloader()

        self.assertEqual(len(loader), 113)

        self.assertFalse(loader.drop_last)

    def test_08_held_out_result_integrity(self):

        summary = self.test_summary

        self.assertEqual(summary["partition"], "test")

        self.assertTrue(
            summary["test_evaluation_completed"]
        )

        self.assertEqual(summary["num_samples"], 7178)

        self.assertEqual(
            summary["test_predictions_generated"],
            7178
        )

        self.assertFalse(summary["model_retrained"])

        self.assertFalse(
            summary["model_selection_changed"]
        )

        self.assertFalse(
            summary["model_parameters_changed"]
        )

        self.assertEqual(
            sha256(self.selection_path),
            summary["selection_record_sha256"]
        )

        self.assertEqual(
            sha256(self.comparison_path),
            summary["comparison_summary_sha256"]
        )

        self.assertEqual(
            summary["checkpoint_sha256"],
            self.selection["expected_checkpoint_sha256"]
        )

        matrix = pd.read_csv(
            RESULTS_DIR / "test/confusion_matrix.csv",
            index_col=0
        )

        self.assertEqual(
            matrix.index.tolist(),
            list(CLASS_NAMES)
        )

        self.assertEqual(
            matrix.columns.tolist(),
            list(CLASS_NAMES)
        )

        values = matrix.to_numpy()

        self.assertEqual(values.shape, (7, 7))
        self.assertEqual(int(values.sum()), 7178)

        correct = int(np.trace(values))

        self.assertEqual(correct, 3666)

        self.assertEqual(
            summary["correct_predictions"],
            correct
        )

        self.assertEqual(
            summary["incorrect_predictions"],
            7178 - correct
        )

        self.assertAlmostEqual(
            summary["metrics"]["accuracy"],
            correct / 7178,
            places=12
        )

        report = pd.read_csv(
            RESULTS_DIR / "test/classification_report.csv",
            index_col=0
        )

        self.assertAlmostEqual(
            report.loc["macro avg", "f1-score"],
            summary["metrics"]["macro_f1"],
            places=12
        )

    def test_09_required_outputs(self):

        expected_files = {
            "evaluation_summary.json",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "classification_report.csv",
            "classification_report.txt",
            "validation_vs_test.csv",
            "per_class_f1.png"
        }

        actual_files = {
            path.name
            for path in (RESULTS_DIR / "test").iterdir()
            if path.is_file()
        }

        self.assertEqual(
            actual_files,
            expected_files
        )

        for filename in expected_files:

            self.assertGreater(
                (
                    RESULTS_DIR / "test" / filename
                ).stat().st_size,
                0
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
