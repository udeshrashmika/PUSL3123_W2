import unittest

import torch
import torch.nn as nn

from src.data.dataloaders import get_dataloaders
from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters
)


class Member1Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        torch.manual_seed(42)

        cls.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        cls.train_loader, cls.val_loader = get_dataloaders()

        cls.model = build_baseline_model().to(cls.device)

        print(f"\nTesting device: {cls.device}")

    def test_01_dataset_sizes(self):

        self.assertEqual(
            len(self.train_loader.dataset), 22967
        )

        self.assertEqual(
            len(self.val_loader.dataset), 5742
        )

    def test_02_partition_overlap(self):

        train_paths = set(
            self.train_loader.dataset.samples["image_path"]
        )

        val_paths = set(
            self.val_loader.dataset.samples["image_path"]
        )

        self.assertFalse(train_paths.intersection(val_paths))

    def test_03_training_batch(self):

        images, labels = next(iter(self.train_loader))

        self.assertEqual(images.shape, (64, 1, 48, 48))
        self.assertEqual(labels.shape, (64,))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)

        self.assertTrue(torch.isfinite(images).all().item())

        self.assertGreaterEqual(images.min().item(), -1.0)
        self.assertLessEqual(images.max().item(), 1.0)

        self.assertGreaterEqual(labels.min().item(), 0)
        self.assertLessEqual(labels.max().item(), 6)

    def test_04_model_parameters(self):

        total, trainable = count_parameters(self.model)

        self.assertEqual(total, 1199495)
        self.assertEqual(trainable, 1199495)

    def test_05_forward_backward(self):

        self.model.train()
        self.model.zero_grad(set_to_none=True)

        images, labels = next(iter(self.train_loader))

        images = images.to(self.device)
        labels = labels.to(self.device)

        outputs = self.model(images)

        self.assertEqual(outputs.shape, (64, 7))
        self.assertTrue(torch.isfinite(outputs).all().item())

        criterion = nn.CrossEntropyLoss()
        loss = criterion(outputs, labels)

        self.assertTrue(torch.isfinite(loss).item())

        loss.backward()

        for parameter in self.model.parameters():

            if parameter.requires_grad:

                self.assertIsNotNone(parameter.grad)

                self.assertTrue(
                    torch.isfinite(parameter.grad).all().item()
                )

    def test_06_validation_batch(self):

        self.model.eval()

        images, labels = next(iter(self.val_loader))

        images = images.to(self.device)
        labels = labels.to(self.device)

        with torch.no_grad():

            outputs = self.model(images)

            loss = nn.CrossEntropyLoss()(outputs, labels)

        self.assertEqual(outputs.shape, (64, 7))

        self.assertTrue(torch.isfinite(outputs).all().item())
        self.assertTrue(torch.isfinite(loss).item())


if __name__ == "__main__":
    unittest.main(verbosity=2)