import torch
import torch.nn as nn

from .baseline_cnn import (
    BaselineCNN,
    NUM_CLASSES,
    count_parameters
)


DROPOUT_PROBABILITY = 0.5


class DropoutCNN(BaselineCNN):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        dropout_probability=DROPOUT_PROBABILITY
    ):

        super().__init__(
            num_classes=num_classes
        )

        self.classifier.insert(
            3,
            nn.Dropout(
                p=dropout_probability
            )
        )


def build_dropout_model(
    num_classes=NUM_CLASSES,
    dropout_probability=DROPOUT_PROBABILITY
):

    return DropoutCNN(
        num_classes=num_classes,
        dropout_probability=dropout_probability
    )


def main():

    print("=" * 65)
    print("FER2013 DROPOUT CNN")
    print("=" * 65)

    model = build_dropout_model()

    print("\nMODEL ARCHITECTURE")
    print(model)

    total, trainable = count_parameters(model)

    print("\nMODEL PARAMETERS")

    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    dummy_input = torch.randn(
        1, 1, 48, 48
    )

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all().item()

    assert total == 1199495
    assert trainable == 1199495

    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    print("\nDropout probability:", DROPOUT_PROBABILITY)

    print("Dropout CNN architecture test passed.")
    print("No model training performed.")


if __name__ == "__main__":

    main()