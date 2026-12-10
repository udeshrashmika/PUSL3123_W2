import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from .dataset import (
    PROJECT_ROOT,
    CLASS_TO_IDX,
    RANDOM_SEED
)

from .preprocessing import get_preprocessing


SPLIT_DIR = PROJECT_ROOT / "results" / "splits"

TRAIN_MANIFEST = SPLIT_DIR / "train_manifest.csv"
VALIDATION_MANIFEST = SPLIT_DIR / "validation_manifest.csv"

BATCH_SIZE = 64
NUM_WORKERS = 0

EXPECTED_TRAIN_IMAGES = 22967
EXPECTED_VALIDATION_IMAGES = 5742


class FERDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        expected_split,
        expected_count,
        transform=None
    ):

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

        self.samples = pd.read_csv(manifest_path)

        self.transform = transform

        required_columns = {
            "image_path",
            "class_name",
            "label",
            "split"
        }

        if not required_columns.issubset(
            self.samples.columns
        ):
            raise ValueError(
                "Manifest contains missing columns."
            )

        if len(self.samples) != expected_count:
            raise ValueError(
                f"Unexpected dataset size: {len(self.samples)}"
            )

        if self.samples[
            list(required_columns)
        ].isna().any().any():
            raise ValueError(
                "Manifest contains missing values."
            )

        if set(self.samples["split"]) != {expected_split}:
            raise ValueError(
                f"Incorrect partition: {expected_split}"
            )

        if self.samples["image_path"].duplicated().any():
            raise ValueError(
                "Duplicate image paths detected."
            )

        expected_labels = self.samples[
            "class_name"
        ].map(CLASS_TO_IDX)

        if not expected_labels.eq(
            self.samples["label"]
        ).all():
            raise ValueError(
                "Incorrect class label mapping."
            )

        if set(self.samples["class_name"]) != set(CLASS_TO_IDX):
            raise ValueError(
                "One or more classes are missing."
            )

        # Verify every image path
        for relative_path in self.samples["image_path"]:

            image_path = PROJECT_ROOT / relative_path

            if not image_path.resolve().is_relative_to(
                (PROJECT_ROOT / "data" / "train").resolve()
            ):
                raise ValueError(
                    f"Unexpected image location: {relative_path}"
                )

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        row = self.samples.iloc[index]

        image_path = PROJECT_ROOT / row["image_path"]

        label = int(row["label"])

        with Image.open(image_path) as image:

            image = image.convert("L")

            if self.transform is not None:
                image = self.transform(image)

        return image, label


def get_datasets():

    transform = get_preprocessing()

    train_dataset = FERDataset(
        manifest_path=TRAIN_MANIFEST,
        expected_split="train",
        expected_count=EXPECTED_TRAIN_IMAGES,
        transform=transform
    )

    validation_dataset = FERDataset(
        manifest_path=VALIDATION_MANIFEST,
        expected_split="validation",
        expected_count=EXPECTED_VALIDATION_IMAGES,
        transform=transform
    )

    train_paths = set(
        train_dataset.samples["image_path"]
    )

    validation_paths = set(
        validation_dataset.samples["image_path"]
    )

    if train_paths.intersection(validation_paths):
        raise ValueError(
            "Training and validation paths overlap."
        )

    return train_dataset, validation_dataset

def get_dataloaders(
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS
):

    train_dataset, validation_dataset = get_datasets()

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        drop_last=False,
        generator=generator
    )

    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        drop_last=False
    )

    return train_loader, validation_loader