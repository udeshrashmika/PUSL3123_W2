"""Class-weighted loss for the FER2013 ablation experiment."""

import pandas as pd
import torch
import torch.nn as nn

from .config import CLASS_NAMES, NUM_CLASSES, CLASS_TO_IDX

from src.data.dataloaders import (
    TRAIN_MANIFEST,
    EXPECTED_TRAIN_IMAGES
)


def get_training_class_counts():
    """Calculate class counts using only the training manifest."""

    samples = pd.read_csv(TRAIN_MANIFEST)

    required_columns = {
        "image_path",
        "class_name",
        "label",
        "split"
    }

    if not required_columns.issubset(samples.columns):
        raise ValueError("Missing training manifest columns.")

    if samples[list(required_columns)].isna().any().any():
        raise ValueError("Missing training manifest values.")

    if len(samples) != EXPECTED_TRAIN_IMAGES:
        raise ValueError("Unexpected training dataset size.")

    if set(samples["split"]) != {"train"}:
        raise ValueError("Only training samples are allowed.")

    if samples["image_path"].duplicated().any():
        raise ValueError("Duplicate training image paths.")

    expected_labels = samples["class_name"].map(CLASS_TO_IDX)

    if not expected_labels.eq(samples["label"]).all():
        raise ValueError("Incorrect class mapping.")

    counts = [
        int((samples["class_name"] == name).sum())
        for name in CLASS_NAMES
    ]

    if any(count <= 0 for count in counts):
        raise ValueError("Every class must contain training images.")

    if sum(counts) != EXPECTED_TRAIN_IMAGES:
        raise ValueError("Invalid class counts.")

    return counts


def calculate_class_weights(counts):
    """Calculate balanced inverse-frequency class weights."""

    if len(counts) != NUM_CLASSES:
        raise ValueError("Unexpected number of classes.")

    if any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Class counts must be positive integers.")

    total = sum(counts)

    weights = [
        total / (NUM_CLASSES * count)
        for count in counts
    ]

    return torch.tensor(weights, dtype=torch.float32)


def get_class_weights(device=None):
    """Return class weights in the original class mapping order."""

    counts = get_training_class_counts()
    weights = calculate_class_weights(counts)

    if device is not None:
        weights = weights.to(device)

    return weights


def build_weighted_criterion(device=None):
    """Create weighted CrossEntropyLoss for training only."""

    return nn.CrossEntropyLoss(
        weight=get_class_weights(device)
    )


def get_class_weight_details():
    """Return JSON-compatible experiment metadata."""

    counts = get_training_class_counts()
    weights = calculate_class_weights(counts)

    return {
        "strategy": "class_weighted_loss",
        "training_only": True,
        "formula": "N / (K * n_c)",
        "class_names": list(CLASS_NAMES),
        "training_class_counts": counts,
        "class_weights": weights.tolist(),
        "validation_loss": "unweighted_cross_entropy"
    }
