"""Classify facial expressions using the selected FER2013 CNN."""

from dataclasses import dataclass

import numpy as np
import torch

from PIL import Image

from src.application.config import (
    CLASS_NAMES,
    DEVICE,
    IMAGE_SIZE,
    NUM_CLASSES,
)

from src.application.model_loader import load_model
from src.data.preprocessing import get_preprocessing


@dataclass(frozen=True)
class Prediction:
    """Store a predicted class and its softmax scores."""

    class_index: int
    label: str
    score: float
    scores: tuple[float, ...]


class EmotionPredictor:
    """Run inference on grayscale face crops."""

    def __init__(self, model=None):

        self.device = torch.device(DEVICE)

        self.model = (
            load_model()
            if model is None
            else model
        )

        self.model.to(self.device)
        self.model.eval()

        self.transform = get_preprocessing()

        self.class_names = CLASS_NAMES

    def preprocess(self, face):
        """Apply the original training-compatible preprocessing."""

        if not isinstance(face, np.ndarray):
            raise TypeError("Face must be a NumPy array.")

        if face.size == 0:
            raise ValueError("Face image is empty.")

        if face.ndim != 2:
            raise ValueError("Expected a grayscale face image.")

        if face.dtype != np.uint8:
            raise ValueError("Expected uint8 image pixels.")

        image = Image.fromarray(face)

        tensor = self.transform(image)

        expected_shape = (1, IMAGE_SIZE, IMAGE_SIZE)

        if tuple(tensor.shape) != expected_shape:
            raise ValueError("Unexpected preprocessing output.")

        if tensor.dtype != torch.float32:
            raise ValueError("Unexpected tensor data type.")

        if not torch.isfinite(tensor).all():
            raise ValueError("Invalid image tensor values.")

        return tensor

    @torch.inference_mode()
    def predict_batch(self, faces):
        """Classify multiple face crops in one forward pass."""

        if len(faces) == 0:
            return []

        tensors = [
            self.preprocess(face)
            for face in faces
        ]

        batch = torch.stack(tensors).to(self.device)

        logits = self.model(batch)

        if tuple(logits.shape) != (len(faces), NUM_CLASSES):
            raise RuntimeError("Unexpected model output shape.")

        if not torch.isfinite(logits).all():
            raise RuntimeError("Invalid model output.")

        probabilities = torch.softmax(logits, dim=1)

        predictions = []

        for row in probabilities.cpu():

            index = int(torch.argmax(row).item())

            prediction = Prediction(
                class_index=index,
                label=self.class_names[index],
                score=float(row[index].item()),
                scores=tuple(float(value) for value in row.tolist()),
            )

            predictions.append(prediction)

        return predictions

    def predict(self, face):
        """Classify a single grayscale face crop."""

        return self.predict_batch([face])[0]
