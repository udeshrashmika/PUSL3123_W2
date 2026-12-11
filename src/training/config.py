from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
)

NUM_CLASSES = len(CLASS_NAMES)

CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

@dataclass(frozen=True)
class TrainingConfig:

    random_seed: int = 42

    image_size: int = 48
    input_channels: int = 1

    batch_size: int = 64
    epochs: int = 20

    learning_rate: float = 0.001
    weight_decay: float = 0.0

    optimizer: str = "Adam"
    loss_function: str = "CrossEntropyLoss"

    num_workers: int = 0

    normalization_mean: tuple = (0.5,)
    normalization_std: tuple = (0.5,)

    selection_metric: str = "validation_macro_f1"

    device: str = "auto"


CONFIG = TrainingConfig()