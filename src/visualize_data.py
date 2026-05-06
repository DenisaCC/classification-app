from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "data" / "raw" / "Train"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def show_random_images():
    plt.figure(figsize=(10, 8))

    for i, cls in enumerate(CLASSES):

        class_path = DATASET_PATH / cls

        images = list(class_path.glob("*"))
        img_path = random.choice(images)

        img = Image.open(img_path)

        plt.subplot(2, 2, i + 1)
        plt.imshow(img)
        plt.title(cls)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    show_random_images()