import csv
from pathlib import Path

import torch

from src.config import (
    DEVICE,
    OUTPUTS_DIR,
    UNET_SEGMENTATION_MODEL_PATH,
    UNET_SEGMENTATION_AUG_MODEL_PATH,
)
from src.segmentation_dataset import get_segmentation_dataloaders
from src.segmentation_models import build_unet


BATCH_SIZE = 4

# Modelul pe care îl evaluăm acum
MODEL_PATH = UNET_SEGMENTATION_AUG_MODEL_PATH

# Threshold pentru evaluare
THRESHOLD = 0.1
OUTPUT_DIR = OUTPUTS_DIR / "segmentation_evaluation_unet_aug_thr01"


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


def extract_plane_from_filename(filename):
    parts = filename.split("_")

    for part in parts:
        if part == "ax":
            return "axial"
        if part == "co":
            return "coronal"
        if part == "sa":
            return "sagittal"

    return "unknown"


def mean(values):
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)


def calculate_metrics_for_one_image(pred_mask, true_mask, smooth=1e-6):
    pred_mask = pred_mask.float()
    true_mask = true_mask.float()

    intersection = (pred_mask * true_mask).sum().item()
    pred_pixels = pred_mask.sum().item()
    true_pixels = true_mask.sum().item()

    union = pred_pixels + true_pixels - intersection

    dice = (2.0 * intersection + smooth) / (pred_pixels + true_pixels + smooth)
    iou = (intersection + smooth) / (union + smooth)

    if true_pixels > 0:
        recall_percent = intersection / true_pixels * 100
    else:
        recall_percent = 0.0

    if pred_pixels > 0:
        precision_percent = intersection / pred_pixels * 100
    else:
        precision_percent = 0.0

    return {
        "dice": dice,
        "iou": iou,
        "true_pixels": int(true_pixels),
        "pred_pixels": int(pred_pixels),
        "intersection_pixels": int(intersection),
        "recall_percent": recall_percent,
        "precision_percent": precision_percent,
    }


def save_csv(results):
    csv_path = OUTPUT_DIR / "metrics_per_image.csv"

    fieldnames = [
        "image",
        "mask",
        "label",
        "plane",
        "dice",
        "iou",
        "recall_percent",
        "precision_percent",
        "true_pixels",
        "pred_pixels",
        "intersection_pixels",
        "max_probability",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nCSV salvat în: {csv_path}")


def write_summary(results):
    summary_path = OUTPUT_DIR / "summary_metrics.txt"

    dice_values = [r["dice"] for r in results]
    iou_values = [r["iou"] for r in results]
    recall_values = [r["recall_percent"] for r in results]
    precision_values = [r["precision_percent"] for r in results]

    no_prediction = [r for r in results if r["pred_pixels"] == 0]
    no_overlap = [r for r in results if r["intersection_pixels"] == 0]

    labels = sorted(set(r["label"] for r in results))
    planes = sorted(set(r["plane"] for r in results))

    with open(summary_path, mode="w", encoding="utf-8") as file:
        file.write("EVALUARE MODEL SEGMENTARE U-NET\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Model evaluat: {MODEL_PATH}\n")
        file.write(f"Threshold: {THRESHOLD}\n")
        file.write(f"Număr imagini test: {len(results)}\n\n")

        file.write("Rezultate generale:\n")
        file.write(f"Dice mediu: {mean(dice_values):.4f}\n")
        file.write(f"IoU mediu: {mean(iou_values):.4f}\n")
        file.write(f"Recall tumoral mediu: {mean(recall_values):.2f}%\n")
        file.write(f"Precision tumoral mediu: {mean(precision_values):.2f}%\n")
        file.write(f"Imagini fără predicție: {len(no_prediction)}\n")
        file.write(f"Imagini fără suprapunere cu masca reală: {len(no_overlap)}\n\n")

        file.write("Performanță pe tip de tumoră:\n")
        for label in labels:
            subset = [r for r in results if r["label"] == label]

            file.write(
                f"{label}: "
                f"count={len(subset)} | "
                f"Dice={mean([r['dice'] for r in subset]):.4f} | "
                f"IoU={mean([r['iou'] for r in subset]):.4f} | "
                f"Recall={mean([r['recall_percent'] for r in subset]):.2f}% | "
                f"Precision={mean([r['precision_percent'] for r in subset]):.2f}% | "
                f"fără suprapunere={len([r for r in subset if r['intersection_pixels'] == 0])}\n"
            )

        file.write("\nPerformanță pe plan imagistic:\n")
        for plane in planes:
            subset = [r for r in results if r["plane"] == plane]

            file.write(
                f"{plane}: "
                f"count={len(subset)} | "
                f"Dice={mean([r['dice'] for r in subset]):.4f} | "
                f"IoU={mean([r['iou'] for r in subset]):.4f} | "
                f"Recall={mean([r['recall_percent'] for r in subset]):.2f}% | "
                f"Precision={mean([r['precision_percent'] for r in subset]):.2f}% | "
                f"fără suprapunere={len([r for r in subset if r['intersection_pixels'] == 0])}\n"
            )

        file.write("\nCele mai slabe 10 imagini:\n")
        for r in sorted(results, key=lambda x: x["dice"])[:10]:
            file.write(
                f"{r['image']} | "
                f"label={r['label']} | plane={r['plane']} | "
                f"Dice={r['dice']:.4f} | IoU={r['iou']:.4f} | "
                f"Recall={r['recall_percent']:.2f}% | "
                f"Precision={r['precision_percent']:.2f}% | "
                f"true_px={r['true_pixels']} | pred_px={r['pred_pixels']} | "
                f"intersection_px={r['intersection_pixels']} | "
                f"max_prob={r['max_probability']:.4f}\n"
            )

        file.write("\nCele mai bune 10 imagini:\n")
        for r in sorted(results, key=lambda x: x["dice"], reverse=True)[:10]:
            file.write(
                f"{r['image']} | "
                f"label={r['label']} | plane={r['plane']} | "
                f"Dice={r['dice']:.4f} | IoU={r['iou']:.4f} | "
                f"Recall={r['recall_percent']:.2f}% | "
                f"Precision={r['precision_percent']:.2f}% | "
                f"true_px={r['true_pixels']} | pred_px={r['pred_pixels']} | "
                f"intersection_px={r['intersection_pixels']} | "
                f"max_prob={r['max_probability']:.4f}\n"
            )

    print(f"Rezumat salvat în: {summary_path}")


def print_summary(results):
    dice_values = [r["dice"] for r in results]
    iou_values = [r["iou"] for r in results]
    recall_values = [r["recall_percent"] for r in results]
    precision_values = [r["precision_percent"] for r in results]

    no_prediction = [r for r in results if r["pred_pixels"] == 0]
    no_overlap = [r for r in results if r["intersection_pixels"] == 0]

    print("\nRezumat evaluare test:")
    print(f"Total imagini evaluate: {len(results)}")
    print(f"Dice mediu: {mean(dice_values):.4f}")
    print(f"IoU mediu:  {mean(iou_values):.4f}")
    print(f"Recall tumoral mediu: {mean(recall_values):.2f}%")
    print(f"Precision tumoral mediu: {mean(precision_values):.2f}%")
    print(f"Imagini fără predicție: {len(no_prediction)}")
    print(f"Imagini fără suprapunere cu masca reală: {len(no_overlap)}")

    print("\nPerformanță pe tip de tumoră:")
    for label in sorted(set(r["label"] for r in results)):
        subset = [r for r in results if r["label"] == label]

        print(
            f"{label}: "
            f"count={len(subset)} | "
            f"Dice={mean([r['dice'] for r in subset]):.4f} | "
            f"IoU={mean([r['iou'] for r in subset]):.4f} | "
            f"Recall={mean([r['recall_percent'] for r in subset]):.2f}% | "
            f"Precision={mean([r['precision_percent'] for r in subset]):.2f}% | "
            f"fără suprapunere={len([r for r in subset if r['intersection_pixels'] == 0])}"
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device folosit: {DEVICE}")
    print(f"Model evaluat: {MODEL_PATH}")
    print(f"Threshold: {THRESHOLD}")

    _, _, test_loader = get_segmentation_dataloaders(
        batch_size=BATCH_SIZE,
        return_paths=True,
    )

    model = build_unet().to(DEVICE)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
        )
    )

    model.eval()

    results = []

    with torch.no_grad():
        for images, masks, image_names, mask_names in test_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > THRESHOLD).float()

            for i in range(images.size(0)):
                pred_mask = preds[i:i + 1]
                true_mask = masks[i:i + 1]
                prob_mask = probs[i:i + 1]

                metrics = calculate_metrics_for_one_image(
                    pred_mask=pred_mask,
                    true_mask=true_mask,
                )

                results.append(
                    {
                        "image": image_names[i],
                        "mask": mask_names[i],
                        "label": extract_label_from_filename(image_names[i]),
                        "plane": extract_plane_from_filename(image_names[i]),
                        "dice": metrics["dice"],
                        "iou": metrics["iou"],
                        "recall_percent": metrics["recall_percent"],
                        "precision_percent": metrics["precision_percent"],
                        "true_pixels": metrics["true_pixels"],
                        "pred_pixels": metrics["pred_pixels"],
                        "intersection_pixels": metrics["intersection_pixels"],
                        "max_probability": float(prob_mask.max().item()),
                    }
                )

    print_summary(results)
    save_csv(results)
    write_summary(results)


if __name__ == "__main__":
    main()