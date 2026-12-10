from torchvision import transforms

IMAGE_SIZE = 48
INPUT_CHANNELS = 1

MEAN = (0.5,)
STD = (0.5,)


def get_preprocessing():

    return transforms.Compose([
        transforms.Grayscale(
            num_output_channels=INPUT_CHANNELS
        ),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])
