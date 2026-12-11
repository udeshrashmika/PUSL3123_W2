import json
import hashlib
import unittest

import torch
import torch.nn as nn

from src.training.config import (
    CONFIG,
    CLASS_NAMES,
    CLASS_TO_IDX,
    PROJECT_ROOT
)

from src.training.engine import (
    set_seed,
    get_device,
    calculate_metrics,
    train_one_epoch,
    evaluate_one_epoch
)

from src.training.run_experiment import EXPERIMENTS
from src.training.train import get_manifest_hashes

from src.data.dataset import CLASS_TO_IDX as ORIGINAL_MAPPING

from src.data.dataloaders import get_dataloaders

from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters
)

from src.models.dropout_cnn import build_dropout_model

from src.models.batchnorm_cnn import build_batchnorm_model


MODEL_BUILDERS = {
    "baseline": build_baseline_model,
    "dropout": build_dropout_model,
    "batchnorm": build_batchnorm_model
}


class Member2Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.device = get_device()

        cls.audit_summary = json.loads(
            (
                PROJECT_ROOT
                / "results"
                / "comparison"
                / "member2"
                / "comparison_summary.json"
            ).read_text(encoding="utf-8")
        )

        cls.train_loader, cls.val_loader = get_dataloaders(
            batch_size=CONFIG.batch_size,
            num_workers=CONFIG.num_workers
        )

        print("\nTesting device:", cls.device)

    def setUp(self):

        set_seed(CONFIG.random_seed)

    def test_01_configuration(self):

        self.assertEqual(CLASS_TO_IDX, ORIGINAL_MAPPING)

        self.assertEqual(len(CLASS_NAMES), 7)

        self.assertEqual(CONFIG.image_size, 48)

        self.assertEqual(CONFIG.input_channels, 1)

        self.assertEqual(CONFIG.batch_size, 64)

        self.assertEqual(CONFIG.epochs, 20)

        self.assertEqual(CONFIG.random_seed, 42)

        self.assertEqual(
            CONFIG.selection_metric,
            "validation_macro_f1"
        )

        self.assertEqual(
            len(self.train_loader.dataset),
            22967
        )

        self.assertEqual(
            len(self.val_loader.dataset),
            5742
        )

    def test_02_experiment_registry(self):

        self.assertIn("dropout", EXPERIMENTS)

        self.assertIn("batchnorm", EXPERIMENTS)

        self.assertEqual(
            EXPERIMENTS["dropout"]["details"][
                "dropout_probability"
            ],
            0.5
        )

        self.assertEqual(
            EXPERIMENTS["batchnorm"]["details"][
                "batchnorm_channels"
            ],
            [32, 64]
        )

    def test_03_model_architectures(self):

        expected_parameters = {
            "baseline": 1199495,
            "dropout": 1199495,
            "batchnorm": 1199687
        }

        for name, builder in MODEL_BUILDERS.items():

            with self.subTest(model=name):

                model = builder().to(self.device)

                total, trainable = count_parameters(model)

                self.assertEqual(
                    total,
                    expected_parameters[name]
                )

                self.assertEqual(
                    trainable,
                    expected_parameters[name]
                )

                model.eval()

                with torch.no_grad():

                    output = model(
                        torch.zeros(
                            4, 1, 48, 48,
                            device=self.device
                        )
                    )

                self.assertEqual(
                    tuple(output.shape),
                    (4, 7)
                )

                self.assertTrue(
                    torch.isfinite(output).all().item()
                )

    def test_04_initial_parameters(self):

        set_seed(CONFIG.random_seed)

        baseline = build_baseline_model()

        original_layers = [
            layer
            for layer in baseline.modules()
            if isinstance(layer, (nn.Conv2d, nn.Linear))
        ]

        for name in ("dropout", "batchnorm"):

            with self.subTest(model=name):

                set_seed(CONFIG.random_seed)

                model = MODEL_BUILDERS[name]()

                layers = [
                    layer
                    for layer in model.modules()
                    if isinstance(
                        layer,
                        (nn.Conv2d, nn.Linear)
                    )
                ]

                self.assertEqual(
                    len(original_layers),
                    len(layers)
                )

                for original, improved in zip(
                    original_layers,
                    layers
                ):

                    self.assertTrue(
                        torch.equal(
                            original.weight,
                            improved.weight
                        )
                    )

                    self.assertTrue(
                        torch.equal(
                            original.bias,
                            improved.bias
                        )
                    )

    def test_05_dropout_behaviour(self):

        model = build_dropout_model()

        layers = [
            layer
            for layer in model.modules()
            if isinstance(layer, nn.Dropout)
        ]

        self.assertEqual(len(layers), 1)

        layer = layers[0]

        self.assertEqual(layer.p, 0.5)

        sample = torch.ones(4096)

        model.train()

        output = layer(sample)

        zero_ratio = (
            (output == 0).float().mean().item()
        )

        self.assertGreaterEqual(zero_ratio, 0.40)
        self.assertLessEqual(zero_ratio, 0.60)

        self.assertTrue(
            torch.all(
                (output == 0) | (output == 2)
            ).item()
        )

        model.eval()

        self.assertTrue(
            torch.equal(layer(sample), sample)
        )

    def test_06_batchnorm_behaviour(self):

        model = build_batchnorm_model()

        layers = [
            layer
            for layer in model.modules()
            if isinstance(layer, nn.BatchNorm2d)
        ]

        self.assertEqual(len(layers), 2)

        self.assertEqual(
            [layer.num_features for layer in layers],
            [32, 64]
        )

        model.train()

        with torch.no_grad():

            model(torch.randn(8, 1, 48, 48))

        for layer in layers:

            self.assertEqual(
                layer.num_batches_tracked.item(),
                1
            )

        state_before = {
            name: tensor.clone()
            for name, tensor in model.state_dict().items()
        }

        model.eval()

        with torch.no_grad():

            model(torch.randn(4, 1, 48, 48))

        for name, tensor in model.state_dict().items():

            self.assertTrue(
                torch.equal(
                    state_before[name],
                    tensor
                )
            )

    def test_07_classification_metrics(self):

        actual = list(range(7)) * 2

        predicted = actual.copy()

        predicted[0] = 1
        predicted[1] = 0

        metrics = calculate_metrics(
            actual,
            predicted
        )

        for metric in (
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1"
        ):

            self.assertAlmostEqual(
                metrics[metric],
                12 / 14,
                places=7
            )

    def test_08_optimizer_updates(self):

        for name, builder in MODEL_BUILDERS.items():

            with self.subTest(model=name):

                model = builder().to(self.device)

                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=CONFIG.learning_rate
                )

                before = [
                    parameter.detach().clone()
                    for parameter in model.parameters()
                ]

                metrics = train_one_epoch(
                    model=model,
                    dataloader=self.train_loader,
                    criterion=nn.CrossEntropyLoss(),
                    optimizer=optimizer,
                    device=self.device,
                    max_batches=1
                )

                self.assertEqual(
                    metrics["num_samples"],
                    CONFIG.batch_size
                )

                self.assertTrue(
                    any(
                        not torch.equal(
                            previous,
                            current.detach()
                        )
                        for previous, current in zip(
                            before,
                            model.parameters()
                        )
                    )
                )

                self.assertTrue(
                    all(
                        torch.isfinite(
                            parameter
                        ).all().item()
                        for parameter in model.parameters()
                    )
                )

    def test_09_validation_state_protection(self):

        for name, builder in MODEL_BUILDERS.items():

            with self.subTest(model=name):

                model = builder().to(self.device)

                state_before = {
                    key: tensor.detach().clone()
                    for key, tensor in model.state_dict().items()
                }

                metrics = evaluate_one_epoch(
                    model=model,
                    dataloader=self.val_loader,
                    criterion=nn.CrossEntropyLoss(),
                    device=self.device,
                    max_batches=1
                )

                self.assertEqual(
                    metrics["num_samples"],
                    CONFIG.batch_size
                )

                self.assertFalse(model.training)

                for key, tensor in model.state_dict().items():

                    self.assertTrue(
                        torch.equal(
                            state_before[key],
                            tensor
                        )
                    )

    def test_10_manifest_integrity(self):

        self.assertEqual(
            get_manifest_hashes(),
            self.audit_summary["manifest_sha256"]
        )

    def test_11_checkpoint_integrity(self):

        expected_epochs = {
            "baseline": 11,
            "dropout": 13,
            "batchnorm": 12
        }

        for name, builder in MODEL_BUILDERS.items():

            with self.subTest(model=name):

                path = (
                    PROJECT_ROOT
                    / "checkpoints"
                    / name
                    / "best_model.pth"
                )

                self.assertTrue(path.is_file())

                fingerprint = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                self.assertEqual(
                    fingerprint,
                    self.audit_summary[
                        "checkpoint_sha256"
                    ][name]
                )

                checkpoint = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True
                )

                self.assertEqual(
                    checkpoint["model_name"],
                    name
                )

                self.assertEqual(
                    checkpoint["run_type"],
                    "full"
                )

                self.assertEqual(
                    checkpoint["epoch"],
                    expected_epochs[name]
                )

                self.assertEqual(
                    checkpoint["class_names"],
                    list(CLASS_NAMES)
                )

                model = builder()

                model.load_state_dict(
                    checkpoint["model_state_dict"],
                    strict=True
                )

                model.eval()

                with torch.no_grad():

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


if __name__ == "__main__":

    unittest.main(verbosity=2)