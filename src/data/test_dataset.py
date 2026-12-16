"""Deterministic held-out FER2013 test dataset loader."""

import hashlib

from pathlib import Path

import torch

from PIL import Image

from torch.utils.data import Dataset, DataLoader

from .dataset import (
    PROJECT_ROOT,
    CLASS_TO_IDX,
    IMAGE_EXTENSIONS
)

from .preprocessing import get_preprocessing


TEST_DIR = PROJECT_ROOT / "data" / "test"

EXPECTED_TEST_COUNTS = {
    "angry": 958,
    "disgust": 111,
    "fear": 1024,
    "happy": 1774,
    "neutral": 1233,
    "sad": 1247,
    "surprise": 831
}

EXPECTED_TEST_IMAGES = 7178


class FERTestDataset(Dataset):

    def __init__(self):

        self.transform = get_preprocessing()
        self.samples = []
        self.class_counts = {}

        if not TEST_DIR.is_dir():
            raise FileNotFoundError(TEST_DIR)

        actual_classes = {
            path.name
            for path in TEST_DIR.iterdir()
            if path.is_dir()
        }

        if actual_classes != set(CLASS_TO_IDX):
            raise ValueError("Unexpected test class directories.")

        test_root = TEST_DIR.resolve()

        for class_name, label in sorted(
            CLASS_TO_IDX.items(),
            key=lambda item: item[1]
        ):

            class_dir = TEST_DIR / class_name

            images = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
                and not path.name.startswith("._")
            )

            if len(images) != EXPECTED_TEST_COUNTS[class_name]:
                raise ValueError(
                    f"Unexpected image count for {class_name}"
                )

            self.class_counts[class_name] = len(images)

            for image_path in images:

                resolved = image_path.resolve()

                if not resolved.is_relative_to(test_root):
                    raise ValueError("Image outside test directory.")

                self.samples.append(
                    (image_path, label)
                )

        if len(self.samples) != EXPECTED_TEST_IMAGES:
            raise ValueError("Unexpected total test image count.")

        resolved_paths = {
            path.resolve()
            for path, _ in self.samples
        }

        if len(resolved_paths) != len(self.samples):
            raise ValueError("Duplicate test image paths.")

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("L")
            image = self.transform(image)

        return image, label

    def get_inventory_sha256(self):

        digest = hashlib.sha256()

        for image_path, label in self.samples:

            relative_path = image_path.relative_to(
                PROJECT_ROOT
            ).as_posix()

            digest.update(
                f"{relative_path},{label}\n".encode("utf-8")
            )

        return digest.hexdigest()


def get_test_dataloader(batch_size=64, num_workers=0):

    dataset = FERTestDataset()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )
