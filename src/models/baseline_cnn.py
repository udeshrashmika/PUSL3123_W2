import torch
import torch.nn as nn

INPUT_CHANNELS = 1
IMAGE_SIZE = 48
NUM_CLASSES = 7

class BaselineCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__()


        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels=INPUT_CHANNELS,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                in_features=64 * 12 * 12,
                out_features=128
            ),

            nn.ReLU(),

            nn.Linear(
                in_features=128,
                out_features=num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


def build_baseline_model(num_classes=NUM_CLASSES):

    return BaselineCNN(
        num_classes=num_classes
    )


def count_parameters(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total_parameters, trainable_parameters

def main():

    print("=" * 65)
    print("FER2013 BASELINE CNN")
    print("=" * 65)

    model = build_baseline_model()

    print("\nMODEL ARCHITECTURE")
    print(model)

    total, trainable = count_parameters(model)

    print("\nMODEL PARAMETERS")
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")

    dummy_input = torch.randn(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    model.eval()

    with torch.no_grad():

        output = model(dummy_input)

    print("\nINPUT AND OUTPUT VERIFICATION")

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all()

    print("\nBaseline CNN architecture test passed.")
    print("No model training performed.")


if __name__ == "__main__":

    main()
