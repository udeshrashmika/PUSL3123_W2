"""Configuration for the real-time facial expression application."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "baseline"
    / "best_model.pth"
)

SELECTION_PATH = (
    PROJECT_ROOT
    / "results"
    / "selection"
    / "final_model.json"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "application"

CHECKPOINT_SHA256 = (
    "10e8fa2b089adb412cea1a2709a708a73be89608eef19cc081ccf695bb98832e"
)

MODEL_NAME = "baseline"
SELECTED_EPOCH = 11
EXPECTED_PARAMETERS = 1_199_495

DEVICE = "cpu"

IMAGE_SIZE = 48
INPUT_CHANNELS = 1

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

NUM_CLASSES = len(CLASS_NAMES)

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

FACE_SCALE_FACTOR = 1.10
FACE_MIN_NEIGHBORS = 7
MIN_FACE_SIZE = (64, 64)

WINDOW_TITLE = "Facial Expression Recognition"

QUIT_KEY = "q"

SHOW_FPS = True
SHOW_SCORES = True

BOX_COLOR = (0, 200, 80)
TEXT_COLOR = (255, 255, 255)
BOX_THICKNESS = 2

FONT_SCALE = 0.65
FONT_THICKNESS = 2
