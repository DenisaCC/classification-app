from pathlib import Path
import torch

# Rădăcina proiectului: project/
BASE_DIR = Path(__file__).resolve().parent.parent

# Date
DATA_DIR = BASE_DIR / "data" / "raw"
TRAIN_DIR = DATA_DIR / "Train"
VAL_DIR = DATA_DIR / "Validation"
TEST_DIR = DATA_DIR / "Test"


# Modele salvate
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

SIMPLE_CNN_MODEL_PATH = CHECKPOINT_DIR / "simple_cnn_model.pth"
RESNET18_MODEL_PATH = CHECKPOINT_DIR / "resnet18_model.pth"
EFFICIENTNET_B0_MODEL_PATH = CHECKPOINT_DIR / "efficientnet_b0_model.pth"

# Setări generale
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
VALIDATION_SPLIT = 0.15

# Pe Windows/PyCharm, num_workers=0 este mai stabil.
# Dacă merge bine la tine, poți pune 2 sau 4.
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalizare ImageNet pentru modele preantrenate
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]