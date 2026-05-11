from pathlib import Path
import torch

# Rădăcina proiectului: project/
BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================================================
# DATE - BRISC 2025
# ==========================================================

DATA_DIR = BASE_DIR / "data"
BRISC_DIR = DATA_DIR / "brisc2025"

# Classification task
CLASSIFICATION_DIR = BRISC_DIR / "classification_task"
TRAIN_DIR = CLASSIFICATION_DIR / "train"
TEST_DIR = CLASSIFICATION_DIR / "test"

# BRISC nu are neapărat folder separat de Validation.
# Vom crea validation set din TRAIN_DIR folosind VALIDATION_SPLIT.
VAL_DIR = None

# Segmentation task
SEGMENTATION_DIR = BRISC_DIR / "segmentation_task"

SEGMENTATION_TRAIN_IMAGES_DIR = SEGMENTATION_DIR / "train" / "images"
SEGMENTATION_TRAIN_MASKS_DIR = SEGMENTATION_DIR / "train" / "masks"

SEGMENTATION_TEST_IMAGES_DIR = SEGMENTATION_DIR / "test" / "images"
SEGMENTATION_TEST_MASKS_DIR = SEGMENTATION_DIR / "test" / "masks"

# ==========================================================
# FOLDERE OUTPUT / CHECKPOINTS
# ==========================================================

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# ==========================================================
# MODELE SALVATE - CLASIFICARE
# ==========================================================

SIMPLE_CNN_MODEL_PATH = CHECKPOINT_DIR / "simple_cnn_brisc_model.pth"
RESNET18_MODEL_PATH = CHECKPOINT_DIR / "resnet18_brisc_model.pth"
EFFICIENTNET_B0_MODEL_PATH = CHECKPOINT_DIR / "efficientnet_b0_brisc_model.pth"

RESNET18_AUG_MODEL_PATH = CHECKPOINT_DIR / "resnet18_brisc_augmented_model.pth"
EFFICIENTNET_B0_AUG_MODEL_PATH = CHECKPOINT_DIR / "efficientnet_b0_brisc_augmented_model.pth"
RESNET18_EXPERIMENT_MODEL_PATH = CHECKPOINT_DIR / "resnet18_experiment_20epochs.pth"

# ==========================================================
# MODELE SALVATE - SEGMENTARE
# ==========================================================

# Model vechi, dacă vrei să-l păstrezi ca referință
UNET_MODEL_PATH = CHECKPOINT_DIR / "unet_brisc_model_5epochs.pth"
ATTENTION_UNET_MODEL_PATH = CHECKPOINT_DIR / "attention_unet_brisc_best.pth"

# Modelul NOU, curat, de la care repornim segmentarea
UNET_SEGMENTATION_MODEL_PATH = CHECKPOINT_DIR / "unet_segmentation_clean_best.pth"
UNET_SEGMENTATION_AUG_MODEL_PATH = CHECKPOINT_DIR / "unet_segmentation_aug_best.pth"

# ==========================================================
# SETĂRI GENERALE
# ==========================================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
VALIDATION_SPLIT = 0.15

# Pe Windows/PyCharm, num_workers=0 este mai stabil.
# Dacă merge bine la tine, poți pune 2 sau 4.
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# CLASE
# ==========================================================

NUM_CLASSES = 4

# Atenție: ordinea exactă trebuie verificată cu train_dataset.classes.
# ImageFolder sortează clasele alfabetic.
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]

# ==========================================================
# NORMALIZARE
# ==========================================================

# Normalizare ImageNet pentru modele preantrenate:
# ResNet18, EfficientNet-B0 etc.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]