import torch
import torch.nn as nn


NUM_CLASSES = 7
INPUT_CHANNELS = 1
IMAGE_SIZE = 48


def convolution_block(
    in_channels,
    out_channels,
    dropout
):
    return nn.Sequential(

        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),

        nn.BatchNorm2d(out_channels),

        nn.ReLU(inplace=True),

        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),

        nn.BatchNorm2d(out_channels),

        nn.ReLU(inplace=True),

        nn.MaxPool2d(
            kernel_size=2,
            stride=2
        ),

        nn.Dropout2d(p=dropout)
    )


class ImprovedCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__()

        self.features = nn.Sequential(

            convolution_block(1, 32, 0.05),

            convolution_block(32, 64, 0.10),

            convolution_block(64, 128, 0.20),

            nn.AdaptiveAvgPool2d((3, 3))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 3 * 3, 256),

            nn.ReLU(inplace=True),

            nn.Dropout(p=0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


def build_improved_model(num_classes=NUM_CLASSES):

    return ImprovedCNN(
        num_classes=num_classes
    )


def main():

    print("=" * 65)
    print("FER2013 IMPROVED CNN")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_improved_model().to(device)

    print("\nMODEL ARCHITECTURE")
    print(model)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nMODEL INFORMATION")
    print("Device:", device)
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")

    model.eval()

    dummy_input = torch.randn(
        64,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.no_grad():

        output = model(dummy_input)

    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    assert output.shape == (64, NUM_CLASSES)
    assert torch.isfinite(output).all().item()

    print("\nImproved CNN architecture test PASSED.")
    print("No model training performed.")


if __name__ == "__main__":

    main()