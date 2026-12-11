import torch
import torch.nn as nn

from .baseline_cnn import (
    BaselineCNN,
    NUM_CLASSES,
    count_parameters
)


BATCHNORM_EPS = 1e-5
BATCHNORM_MOMENTUM = 0.1


class BatchNormCNN(BaselineCNN):

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__(num_classes=num_classes)

        self.features.insert(
            1,
            nn.BatchNorm2d(
                num_features=32,
                eps=BATCHNORM_EPS,
                momentum=BATCHNORM_MOMENTUM
            )
        )

        self.features.insert(
            5,
            nn.BatchNorm2d(
                num_features=64,
                eps=BATCHNORM_EPS,
                momentum=BATCHNORM_MOMENTUM
            )
        )


def build_batchnorm_model(num_classes=NUM_CLASSES):

    return BatchNormCNN(
        num_classes=num_classes
    )


def main():

    print("=" * 65)
    print("FER2013 BATCH NORMALISATION CNN")
    print("=" * 65)

    model = build_batchnorm_model()

    print("\nMODEL ARCHITECTURE")
    print(model)

    total, trainable = count_parameters(model)

    print("\nMODEL PARAMETERS")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    assert total == 1199687
    assert trainable == 1199687

    dummy_input = torch.randn(1, 1, 48, 48)

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all().item()

    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    print("\nBatchNorm epsilon:", BATCHNORM_EPS)
    print("BatchNorm momentum:", BATCHNORM_MOMENTUM)

    print("\nBatchNorm architecture test passed.")
    print("No model training performed.")


if __name__ == "__main__":

    main()