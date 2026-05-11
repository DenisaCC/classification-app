from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.config import (
    DEVICE,
    OUTPUTS_DIR,
    UNET_SEGMENTATION_MODEL_PATH,
)
from src.segmentation_dataset import get_segmentation_dataloaders
from src.segmentation_models import build_unet


BATCH_SIZE = 4
THRESHOLD = 0.2

SAMPLES_PER_LABEL = 10

OUTPUT_DIR = OUTPUTS_DIR / "unet_segmentation_predictions_balanced"


def extract_label_from_filename(filename):
    parts = filename.split("_")

    for part in parts:
        if part == "gl":
            return "glioma"
        if part == "me":
            return "meningioma"
        if part == "pi":
            return "pituitary"
        if part == "no":
            return "no_tumor"

    return "unknown"


def image_for_display(image_tensor):
    image = image_tensor.detach().cpu().permute(1, 2, 0)

    image_min = image.min()
    image_max = image.max()

    image = (image - image_min) / (image_max - image_min + 1e-6)

    return image.numpy()


def save_prediction(
    image_tensor,
    true_mask_tensor,
    prob_mask_tensor,
    pred_mask_tensor,
    image_name,
    label,
    index,
):
    image = image_for_display(image_tensor)

    true_mask = true_mask_tensor.detach().cpu().squeeze(0).numpy()
    prob_mask = prob_mask_tensor.detach().cpu().squeeze(0).numpy()
    pred_mask = pred_mask_tensor.detach().cpu().squeeze(0).numpy()

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    axes[0].imshow(image)
    axes[0].set_title("Imagine RMN")
    axes[0].axis("off")

    axes[1].imshow(true_mask, cmap="gray")
    axes[1].set_title("Masca reală")
    axes[1].axis("off")

    axes[2].imshow(prob_mask, cmap="gray")
    axes[2].set_title("Probabilitate model")
    axes[2].axis("off")

    axes[3].imshow(pred_mask, cmap="gray")
    axes[3].set_title(f"Predicție > {THRESHOLD}")
    axes[3].axis("off")

    axes[4].imshow(image)
    axes[4].imshow(pred_mask, alpha=0.45, cmap="Reds")
    axes[4].set_title("Overlay predicție")
    axes[4].axis("off")

    plt.suptitle(f"{image_name} | label={label}")
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{label}_{index:03d}_{image_name}.png"
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device folosit: {DEVICE}")
    print(f"Model: {UNET_SEGMENTATION_MODEL_PATH}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Output: {OUTPUT_DIR}")

    _, _, test_loader = get_segmentation_dataloaders(
        batch_size=BATCH_SIZE,
        return_paths=True,
    )

    model = build_unet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            UNET_SEGMENTATION_MODEL_PATH,
            map_location=DEVICE,
        )
    )

    model.eval()

    saved_per_label = defaultdict(int)

    with torch.no_grad():
        for images, masks, image_names, mask_names in test_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > THRESHOLD).float()

            for i in range(images.size(0)):
                image_name = image_names[i]
                label = extract_label_from_filename(image_name)

                if label == "unknown":
                    continue

                if saved_per_label[label] >= SAMPLES_PER_LABEL:
                    continue

                save_prediction(
                    image_tensor=images[i],
                    true_mask_tensor=masks[i],
                    prob_mask_tensor=probs[i],
                    pred_mask_tensor=preds[i],
                    image_name=image_name,
                    label=label,
                    index=saved_per_label[label] + 1,
                )

                saved_per_label[label] += 1

            print(f"Salvate până acum: {dict(saved_per_label)}")

            tumor_labels = ["glioma", "meningioma", "pituitary"]

            if all(saved_per_label[label] >= SAMPLES_PER_LABEL for label in tumor_labels):
                break

    print("\nFinal:")
    for label, count in saved_per_label.items():
        print(f"{label}: {count}")

    print(f"\nImagini salvate în: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()