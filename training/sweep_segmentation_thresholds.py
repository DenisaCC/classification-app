import torch

from src.config import (
    DEVICE,
    UNET_SEGMENTATION_MODEL_PATH,
)
from src.segmentation_dataset import get_segmentation_dataloaders
from src.segmentation_models import build_unet
from src.segmentation_train_utils import calculate_metrics


BATCH_SIZE = 4
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def evaluate_threshold(model, dataloader, device, threshold):
    model.eval()

    dice_tumor_values = []
    iou_tumor_values = []
    dice_all_values = []

    with torch.no_grad():
        for images, masks, image_names, mask_names in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            for i in range(images.size(0)):
                single_logits = logits[i:i + 1]
                single_mask = masks[i:i + 1]

                metrics = calculate_metrics(
                    logits=single_logits,
                    targets=single_mask,
                    threshold=threshold,
                )

                dice_all_values.append(metrics["dice_all"])

                if metrics["dice_tumor"] is not None:
                    dice_tumor_values.append(metrics["dice_tumor"])
                    iou_tumor_values.append(metrics["iou_tumor"])

    mean_dice_all = sum(dice_all_values) / len(dice_all_values)

    if dice_tumor_values:
        mean_dice_tumor = sum(dice_tumor_values) / len(dice_tumor_values)
        mean_iou_tumor = sum(iou_tumor_values) / len(iou_tumor_values)
    else:
        mean_dice_tumor = 0.0
        mean_iou_tumor = 0.0

    return mean_dice_all, mean_dice_tumor, mean_iou_tumor


def main():
    print(f"Device folosit: {DEVICE}")
    print(f"Model: {UNET_SEGMENTATION_MODEL_PATH}")

    _, val_loader, test_loader = get_segmentation_dataloaders(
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

    print("\nEvaluare threshold-uri pe validation:")
    print("-" * 70)

    best_threshold = None
    best_val_dice_tumor = -1.0

    for threshold in THRESHOLDS:
        val_dice_all, val_dice_tumor, val_iou_tumor = evaluate_threshold(
            model=model,
            dataloader=val_loader,
            device=DEVICE,
            threshold=threshold,
        )

        print(
            f"Threshold: {threshold:.1f} | "
            f"Val Dice all: {val_dice_all:.4f} | "
            f"Val Dice tumor: {val_dice_tumor:.4f} | "
            f"Val IoU tumor: {val_iou_tumor:.4f}"
        )

        if val_dice_tumor > best_val_dice_tumor:
            best_val_dice_tumor = val_dice_tumor
            best_threshold = threshold

    print("-" * 70)
    print(
        f"Cel mai bun threshold pe validation: {best_threshold:.1f} | "
        f"Val Dice tumor: {best_val_dice_tumor:.4f}"
    )

    test_dice_all, test_dice_tumor, test_iou_tumor = evaluate_threshold(
        model=model,
        dataloader=test_loader,
        device=DEVICE,
        threshold=best_threshold,
    )

    print(f"\nTest final cu threshold={best_threshold:.1f}:")
    print(f"Test Dice all:   {test_dice_all:.4f}")
    print(f"Test Dice tumor: {test_dice_tumor:.4f}")
    print(f"Test IoU tumor:  {test_iou_tumor:.4f}")


if __name__ == "__main__":
    main()