import hashlib
from pathlib import Path
import torch
from src.models.baseline_cnn import build_baseline_model
from src.models.improved_cnn import build_improved_model
from src.application.config import (
    PROJECT_ROOT,
    CHECKPOINT_PATH,
    CHECKPOINT_SHA256,
    DEVICE,
    EXPECTED_PARAMETERS,
    MODEL_NAME,
    NUM_CLASSES,
    CLASS_NAMES,
    SELECTED_EPOCH,
    IMAGE_SIZE,
    INPUT_CHANNELS,
)


MODEL_REGISTRY = {

    "baseline": {

        "checkpoint_path": CHECKPOINT_PATH,

        "sha256": CHECKPOINT_SHA256,

        "epoch": SELECTED_EPOCH,

        "parameters": EXPECTED_PARAMETERS,

        "builder": build_baseline_model
    },

    "improved": {

        "checkpoint_path": (
            PROJECT_ROOT
            / "checkpoints"
            / "improved"
            / "best_model.pth"
        ),

        "sha256": (
            "c7920954aaa6d126c7a6ad0c94f569aa512ad94533"
            "d594f95e2a320c15b58e76"
        ),

        "epoch": 50,

        "parameters": 583847,

        "builder": build_improved_model
    }
}


def get_model_spec(model_name):

    if model_name not in MODEL_REGISTRY:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    return MODEL_REGISTRY[model_name]


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a checkpoint."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def verify_checkpoint(
    path=None,
    *,
    model_name=MODEL_NAME
):
    """Verify the checkpoint against its registered fingerprint."""

    spec = get_model_spec(model_name)

    path = Path(
        spec["checkpoint_path"]
        if path is None
        else path
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Trained checkpoint not found: {path}"
        )

    actual_hash = calculate_sha256(path)

    if actual_hash != spec["sha256"]:

        raise ValueError(
            f"Checkpoint SHA-256 verification failed: {model_name}"
        )


def load_model(
    checkpoint_path=None,
    *,
    model_name=MODEL_NAME
):
    """Restore the selected trained CNN for inference."""

    spec = get_model_spec(model_name)

    checkpoint_path = Path(
        spec["checkpoint_path"]
        if checkpoint_path is None
        else checkpoint_path
    )

    verify_checkpoint(
        checkpoint_path,
        model_name=model_name
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):

        raise ValueError(
            "Invalid checkpoint format."
        )

    if checkpoint.get("model_name") != model_name:

        raise ValueError(
            "Unexpected model architecture."
        )

    if checkpoint.get("epoch") != spec["epoch"]:

        raise ValueError(
            "Unexpected checkpoint epoch."
        )

    if checkpoint.get("run_type") != "full":

        raise ValueError(
            "A full training checkpoint is required."
        )

    if checkpoint.get("class_names") != list(CLASS_NAMES):

        raise ValueError(
            "Checkpoint class mapping mismatch."
        )

    expected_preprocessing = {

        "image_size": IMAGE_SIZE,

        "input_channels": INPUT_CHANNELS,

        "mean": (0.5,),

        "std": (0.5,)
    }

    if checkpoint.get("preprocessing") != expected_preprocessing:

        raise ValueError(
            "Checkpoint preprocessing mismatch."
        )

    if "model_state_dict" not in checkpoint:

        raise ValueError(
            "Model weights are missing."
        )

    model = spec["builder"](
        num_classes=NUM_CLASSES
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if parameter_count != spec["parameters"]:

        raise ValueError(
            "Unexpected model parameter count."
        )

    model.to(DEVICE)

    model.eval()

    model.requires_grad_(False)

    return model