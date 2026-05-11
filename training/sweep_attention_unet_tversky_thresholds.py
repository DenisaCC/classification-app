from pathlib import Path
import csv
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF

from src.attention_unet import AttentionUNet


# =========================
# CONFIG
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_IMAGES_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "images"
TEST_MASKS_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "masks"

MODEL_PATH = ROOT_DIR / "checkpoints" / "attention_unet_tversky_hardweighted_best.pth"

OUTPUT_DIR = ROOT_DIR / "outputs" / "threshold_sweep_attention_unet_tversky_hardweighted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_SUMMARY_CSV = OUTPUT_DIR / "threshold_summary.csv"
PER_CLASS_CSV = OUTPUT_DIR / "threshold_per_class_summary.csv"
SUMMARY_TXT = OUTPUT_DIR / "best_threshold_summary.txt"

IMAGE_SIZE = 224
BATCH_SIZE = 4

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# DATASET
# =========================

class BrainTumorSegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)

        image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            image_paths.extend(list(self.images_dir.glob(ext)))

        image_paths = sorted(image_paths)

        mask_paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            mask_paths.extend(list(self.masks_dir.glob(ext)))

        mask_paths = sorted(mask_paths)
        masks_by_stem = {p.stem: p for p in mask_paths}

        self.pairs = []
        for image_path in image_paths:
            mask_path = masks_by_stem.get(image_path.stem)

            if mask_path is not None:
                self.pairs.append((image_path, mask_path))

        if len(self.pairs) == 0:
            raise RuntimeError(f"Nu s-au găsit perechi imagine-mască în {images_dir}")

        print(f"Dataset creat: {images_dir}")
        print(f"Număr perechi imagine-mască: {len(self.pairs)}")
        print("Augmentări train: False")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = TF.resize(
            image,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            interpolation=TF.InterpolationMode.BILINEAR,
        )

        mask = TF.resize(
            mask,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            interpolation=TF.InterpolationMode.NEAREST,
        )

        image = TF.to_tensor(image)

        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        tumor_type = get_tumor_type_from_name(image_path.name)

        return image, mask, image_path.name, tumor_type


# =========================
# UTILS
# =========================

def get_tumor_type_from_name(filename):
    """
    Exemplu nume fișier:
    brisc2025_test_00001_gl_ax_t1

    gl = glioma
    me = meningioma
    pi = pituitary
    """

    stem = Path(filename).stem.lower()
    parts = stem.split("_")

    if "gl" in parts:
        return "glioma"

    if "me" in parts:
        return "meningioma"

    if "pi" in parts:
        return "pituitary"

    return "unknown"


def calculate_metrics(pred, target, smooth=1e-6):
    pred = pred.float().view(-1)
    target = target.float().view(-1)

    intersection = (pred * target).sum()

    pred_sum = pred.sum()
    target_sum = target.sum()

    pred_sum_value = pred_sum.item()
    target_sum_value = target_sum.item()
    intersection_value = intersection.item()

    no_prediction = pred_sum_value == 0
    no_target = target_sum_value == 0
    no_overlap = intersection_value == 0

    # Caz normal: există mască reală și există predicție
    if not no_prediction and not no_target:
        dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
        iou = (intersection + smooth) / (pred_sum + target_sum - intersection + smooth)
        recall = (intersection + smooth) / (target_sum + smooth)
        precision = (intersection + smooth) / (pred_sum + smooth)

        return {
            "dice": dice.item(),
            "iou": iou.item(),
            "recall": recall.item(),
            "precision": precision.item(),
            "no_prediction": no_prediction,
            "no_overlap": no_overlap,
        }

    # Există tumoră reală, dar modelul nu prezice nimic
    if no_prediction and not no_target:
        return {
            "dice": 0.0,
            "iou": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "no_prediction": True,
            "no_overlap": True,
        }

    # Nu există tumoră reală, dar modelul prezice ceva
    if not no_prediction and no_target:
        return {
            "dice": 0.0,
            "iou": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "no_prediction": False,
            "no_overlap": True,
        }

    # Nu există nici mască reală, nici predicție
    # În datasetul tău de segmentare probabil nu apare cazul ăsta,
    # dar îl tratăm corect pentru siguranță.
    return {
        "dice": 1.0,
        "iou": 1.0,
        "recall": 1.0,
        "precision": 1.0,
        "no_prediction": True,
        "no_overlap": False,
    }


def average(values):
    if len(values) == 0:
        return 0.0

    return sum(values) / len(values)


def create_stats_container():
    return {
        "dice": [],
        "iou": [],
        "recall": [],
        "precision": [],
        "no_prediction": 0,
        "no_overlap": 0,
        "count": 0,
    }


# =========================
# MAIN
# =========================

def main():
    print(f"Device folosit: {DEVICE}")
    print(f"Model evaluat: {MODEL_PATH}")
    print(f"Threshold-uri testate: {THRESHOLDS}")

    dataset = BrainTumorSegmentationDataset(
        images_dir=TEST_IMAGES_DIR,
        masks_dir=TEST_MASKS_DIR,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = AttentionUNet(
        in_channels=3,
        out_channels=1,
        base_channels=32,
    ).to(DEVICE)

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.eval()

    global_stats = {
        threshold: create_stats_container()
        for threshold in THRESHOLDS
    }

    per_class_stats = {
        threshold: defaultdict(create_stats_container)
        for threshold in THRESHOLDS
    }

    with torch.no_grad():
        for images, masks, filenames, tumor_types in dataloader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits)

            for threshold in THRESHOLDS:
                preds = (probs >= threshold).float()

                for i in range(images.size(0)):
                    metrics = calculate_metrics(
                        pred=preds[i],
                        target=masks[i],
                    )

                    tumor_type = tumor_types[i]

                    global_stats[threshold]["dice"].append(metrics["dice"])
                    global_stats[threshold]["iou"].append(metrics["iou"])
                    global_stats[threshold]["recall"].append(metrics["recall"])
                    global_stats[threshold]["precision"].append(metrics["precision"])
                    global_stats[threshold]["count"] += 1

                    if metrics["no_prediction"]:
                        global_stats[threshold]["no_prediction"] += 1

                    if metrics["no_overlap"]:
                        global_stats[threshold]["no_overlap"] += 1

                    per_class_stats[threshold][tumor_type]["dice"].append(metrics["dice"])
                    per_class_stats[threshold][tumor_type]["iou"].append(metrics["iou"])
                    per_class_stats[threshold][tumor_type]["recall"].append(metrics["recall"])
                    per_class_stats[threshold][tumor_type]["precision"].append(metrics["precision"])
                    per_class_stats[threshold][tumor_type]["count"] += 1

                    if metrics["no_prediction"]:
                        per_class_stats[threshold][tumor_type]["no_prediction"] += 1

                    if metrics["no_overlap"]:
                        per_class_stats[threshold][tumor_type]["no_overlap"] += 1

    summary_rows = []

    print()
    print("Rezumat threshold sweep:")
    print("-" * 100)

    for threshold in THRESHOLDS:
        stats = global_stats[threshold]

        mean_dice = average(stats["dice"])
        mean_iou = average(stats["iou"])
        mean_recall = average(stats["recall"])
        mean_precision = average(stats["precision"])

        row = {
            "threshold": threshold,
            "dice": mean_dice,
            "iou": mean_iou,
            "recall": mean_recall,
            "precision": mean_precision,
            "no_prediction": stats["no_prediction"],
            "no_overlap": stats["no_overlap"],
            "count": stats["count"],
        }

        summary_rows.append(row)

        print(
            f"Threshold={threshold:.1f} | "
            f"Dice={mean_dice:.4f} | "
            f"IoU={mean_iou:.4f} | "
            f"Recall={mean_recall * 100:.2f}% | "
            f"Precision={mean_precision * 100:.2f}% | "
            f"fără predicție={stats['no_prediction']} | "
            f"fără suprapunere={stats['no_overlap']}"
        )

    best_by_dice = max(summary_rows, key=lambda x: x["dice"])
    best_by_iou = max(summary_rows, key=lambda x: x["iou"])

    print("-" * 100)
    print()
    print("Cel mai bun threshold după Dice:")
    print(
        f"Threshold={best_by_dice['threshold']:.1f} | "
        f"Dice={best_by_dice['dice']:.4f} | "
        f"IoU={best_by_dice['iou']:.4f} | "
        f"Recall={best_by_dice['recall'] * 100:.2f}% | "
        f"Precision={best_by_dice['precision'] * 100:.2f}%"
    )

    print()
    print("Cel mai bun threshold după IoU:")
    print(
        f"Threshold={best_by_iou['threshold']:.1f} | "
        f"Dice={best_by_iou['dice']:.4f} | "
        f"IoU={best_by_iou['iou']:.4f} | "
        f"Recall={best_by_iou['recall'] * 100:.2f}% | "
        f"Precision={best_by_iou['precision'] * 100:.2f}%"
    )

    # Salvare CSV general
    with open(THRESHOLD_SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "threshold",
                "dice",
                "iou",
                "recall",
                "precision",
                "no_prediction",
                "no_overlap",
                "count",
            ],
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    # Salvare CSV pe clase
    per_class_rows = []

    for threshold in THRESHOLDS:
        for tumor_type, stats in per_class_stats[threshold].items():
            per_class_rows.append({
                "threshold": threshold,
                "tumor_type": tumor_type,
                "count": stats["count"],
                "dice": average(stats["dice"]),
                "iou": average(stats["iou"]),
                "recall": average(stats["recall"]),
                "precision": average(stats["precision"]),
                "no_prediction": stats["no_prediction"],
                "no_overlap": stats["no_overlap"],
            })

    with open(PER_CLASS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "threshold",
                "tumor_type",
                "count",
                "dice",
                "iou",
                "recall",
                "precision",
                "no_prediction",
                "no_overlap",
            ],
        )

        writer.writeheader()
        writer.writerows(per_class_rows)

    # Salvare TXT
    with open(SUMMARY_TXT, mode="w", encoding="utf-8") as f:
        f.write("Threshold sweep - Attention U-Net\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Model evaluat: {MODEL_PATH}\n")
        f.write(f"Total imagini evaluate: {len(dataset)}\n")
        f.write(f"Threshold-uri testate: {THRESHOLDS}\n\n")

        f.write("Rezumat general:\n")
        for row in summary_rows:
            f.write(
                f"Threshold={row['threshold']:.1f} | "
                f"Dice={row['dice']:.4f} | "
                f"IoU={row['iou']:.4f} | "
                f"Recall={row['recall'] * 100:.2f}% | "
                f"Precision={row['precision'] * 100:.2f}% | "
                f"fără predicție={row['no_prediction']} | "
                f"fără suprapunere={row['no_overlap']}\n"
            )

        f.write("\nCel mai bun threshold după Dice:\n")
        f.write(
            f"Threshold={best_by_dice['threshold']:.1f} | "
            f"Dice={best_by_dice['dice']:.4f} | "
            f"IoU={best_by_dice['iou']:.4f} | "
            f"Recall={best_by_dice['recall'] * 100:.2f}% | "
            f"Precision={best_by_dice['precision'] * 100:.2f}%\n"
        )

        f.write("\nCel mai bun threshold după IoU:\n")
        f.write(
            f"Threshold={best_by_iou['threshold']:.1f} | "
            f"Dice={best_by_iou['dice']:.4f} | "
            f"IoU={best_by_iou['iou']:.4f} | "
            f"Recall={best_by_iou['recall'] * 100:.2f}% | "
            f"Precision={best_by_iou['precision'] * 100:.2f}%\n"
        )

    print()
    print(f"CSV general salvat în: {THRESHOLD_SUMMARY_CSV}")
    print(f"CSV pe clase salvat în: {PER_CLASS_CSV}")
    print(f"Rezumat salvat în: {SUMMARY_TXT}")


if __name__ == "__main__":
    main()