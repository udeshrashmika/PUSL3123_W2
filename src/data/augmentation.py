"""Training-only augmentation for the FER2013 ablation experiment."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .preprocessing import (
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MEAN,
    STD
)

FLIP_PROBABILITY = 0.5
ROTATION_DEGREES = 10
TRANSLATION = (0.10, 0.10)
SCALE_RANGE = (0.95, 1.05)
BRIGHTNESS = 0.10
CONTRAST = 0.10


def get_training_augmentation():
    """Return the training-only image transformation pipeline."""

    return transforms.Compose([
        transforms.Grayscale(
            num_output_channels=INPUT_CHANNELS
        ),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=FLIP_PROBABILITY
        ),

        transforms.RandomAffine(
            degrees=ROTATION_DEGREES,
            translate=TRANSLATION,
            scale=SCALE_RANGE,
            interpolation=InterpolationMode.BILINEAR,
            fill=127
        ),

        transforms.ColorJitter(
            brightness=BRIGHTNESS,
            contrast=CONTRAST
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])


def get_augmentation_details():
    """Return JSON-compatible experimental settings."""

    return {
        "strategy": "data_augmentation",
        "training_only": True,
        "horizontal_flip_probability": FLIP_PROBABILITY,
        "rotation_degrees": ROTATION_DEGREES,
        "translation": list(TRANSLATION),
        "scale_range": list(SCALE_RANGE),
        "brightness": BRIGHTNESS,
        "contrast": CONTRAST,
        "interpolation": "bilinear",
        "fill": 127
    }
