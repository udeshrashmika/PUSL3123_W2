"""Load and verify the selected FER2013 baseline CNN."""

import hashlib
from pathlib import Path

import torch

from src.models.baseline_cnn import build_baseline_model

from src.application.config import (
    CHECKPOINT_PATH,
    CHECKPOINT_SHA256,
    DEVICE,
    EXPECTED_PARAMETERS,
    MODEL_NAME,
    NUM_CLASSES,
    SELECTED_EPOCH,
)


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a checkpoint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def verify_checkpoint(path: Path = CHECKPOINT_PATH) -> None:
    """Reject missing or unexpected model checkpoints."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {path}"
        )

    actual_hash = calculate_sha256(path)

    if actual_hash != CHECKPOINT_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 verification failed."
        )


def load_model(checkpoint_path: Path = CHECKPOINT_PATH):
    """Restore the trained baseline CNN for CPU inference."""

    checkpoint_path = Path(checkpoint_path)

    verify_checkpoint(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if checkpoint.get("model_name") != MODEL_NAME:
        raise ValueError("Unexpected model architecture.")

    if checkpoint.get("epoch") != SELECTED_EPOCH:
        raise ValueError("Unexpected checkpoint epoch.")

    if checkpoint.get("run_type") != "full":
        raise ValueError("A full training checkpoint is required.")

    if "model_state_dict" not in checkpoint:
        raise ValueError("Model weights are missing.")

    model = build_baseline_model(
        num_classes=NUM_CLASSES
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if parameter_count != EXPECTED_PARAMETERS:
        raise ValueError("Unexpected model parameter count.")

    model.to(DEVICE)
    model.eval()
    model.requires_grad_(False)

    return model
