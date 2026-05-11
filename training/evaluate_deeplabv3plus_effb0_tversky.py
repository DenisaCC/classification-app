from pathlib import Path
import csv
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF

import segmentation_models_pytorch as smp


# =========================
# CONFIG
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_IMAGES_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "images"
TEST_MASKS_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "masks"

MODEL_PATH = ROOT_DIR / "checkpoints" / "deeplabv3plus_effb0_tversky_brisc_best.pth"

OUTPUT_DIR = ROOT_DIR / "outputs" / "segmentation_evaluation_deeplabv3plus_effb0_tversky_thr05"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "metrics_per_image.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary_metrics.txt"

IMAGE_SIZE = 224
BATCH_SIZE = 4
THRESHOLD = 0.5

ENCODER_NAME = "efficientnet-b0"
ENCODER_WEIGHTS = "imagenet"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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
        image = TF.normalize(
            image,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )

        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        tumor_type = get_tumor_type_from_name(image_path.name)

        return image, mask, image_path.name, tumor_type


# =========================
# UTILS
# =========================

def get_tumor_type_from_name(filename):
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

    if no_prediction and not no_target:
        return {
            "dice": 0.0,
            "iou": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "no_prediction": True,
            "no_overlap": True,
        }

    if not no_prediction and no_target:
        return {
            "dice": 0.0,
            "iou": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "no_prediction": False,
            "no_overlap": True,
        }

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


# =========================
# MAIN
# =========================

def main():
    print(f"Device folosit: {DEVICE}")
    print(f"Model evaluat: {MODEL_PATH}")
    print(f"Threshold: {THRESHOLD}")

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

    model = smp.DeepLabV3Plus(
        encoder_name=ENCODER_NAME,
        encoder_weights=ENCODER_WEIGHTS,
        in_channels=3,
        classes=1,
        activation=None,
    ).to(DEVICE)

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.eval()

    all_rows = []

    dice_scores = []
    iou_scores = []
    recall_scores = []
    precision_scores = []

    no_prediction_count = 0
    no_overlap_count = 0

    per_class = defaultdict(lambda: {
        "dice": [],
        "iou": [],
        "recall": [],
        "precision": [],
        "no_prediction": 0,
        "no_overlap": 0,
        "count": 0,
    })

    with torch.no_grad():
        for images, masks, filenames, tumor_types in dataloader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs >= THRESHOLD).float()

            for i in range(images.size(0)):
                metrics = calculate_metrics(
                    pred=preds[i],
                    target=masks[i],
                )

                filename = filenames[i]
                tumor_type = tumor_types[i]

                dice_scores.append(metrics["dice"])
                iou_scores.append(metrics["iou"])
                recall_scores.append(metrics["recall"])
                precision_scores.append(metrics["precision"])

                if metrics["no_prediction"]:
                    no_prediction_count += 1

                if metrics["no_overlap"]:
                    no_overlap_count += 1

                per_class[tumor_type]["dice"].append(metrics["dice"])
                per_class[tumor_type]["iou"].append(metrics["iou"])
                per_class[tumor_type]["recall"].append(metrics["recall"])
                per_class[tumor_type]["precision"].append(metrics["precision"])
                per_class[tumor_type]["count"] += 1

                if metrics["no_prediction"]:
                    per_class[tumor_type]["no_prediction"] += 1

                if metrics["no_overlap"]:
                    per_class[tumor_type]["no_overlap"] += 1

                all_rows.append({
                    "filename": filename,
                    "tumor_type": tumor_type,
                    "dice": metrics["dice"],
                    "iou": metrics["iou"],
                    "recall": metrics["recall"],
                    "precision": metrics["precision"],
                    "no_prediction": metrics["no_prediction"],
                    "no_overlap": metrics["no_overlap"],
                })

    mean_dice = average(dice_scores)
    mean_iou = average(iou_scores)
    mean_recall = average(recall_scores)
    mean_precision = average(precision_scores)

    print()
    print("Rezumat evaluare test:")
    print(f"Total imagini evaluate: {len(dataset)}")
    print(f"Dice mediu: {mean_dice:.4f}")
    print(f"IoU mediu:  {mean_iou:.4f}")
    print(f"Recall tumoral mediu: {mean_recall * 100:.2f}%")
    print(f"Precision tumoral mediu: {mean_precision * 100:.2f}%")
    print(f"Imagini fără predicție: {no_prediction_count}")
    print(f"Imagini fără suprapunere cu masca reală: {no_overlap_count}")

    print()
    print("Performanță pe tip de tumoră:")

    for tumor_type, stats in per_class.items():
        print(
            f"{tumor_type}: "
            f"count={stats['count']} | "
            f"Dice={average(stats['dice']):.4f} | "
            f"IoU={average(stats['iou']):.4f} | "
            f"Recall={average(stats['recall']) * 100:.2f}% | "
            f"Precision={average(stats['precision']) * 100:.2f}% | "
            f"fără predicție={stats['no_prediction']} | "
            f"fără suprapunere={stats['no_overlap']}"
        )

    with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "tumor_type",
                "dice",
                "iou",
                "recall",
                "precision",
                "no_prediction",
                "no_overlap",
            ],
        )

        writer.writeheader()
        writer.writerows(all_rows)

    with open(SUMMARY_PATH, mode="w", encoding="utf-8") as f:
        f.write("Rezumat evaluare DeepLabV3+ EfficientNet-B0 + Tversky\n")
        f.write("=" * 60 + "\n")
        f.write(f"Model evaluat: {MODEL_PATH}\n")
        f.write(f"Threshold: {THRESHOLD}\n")
        f.write(f"Total imagini evaluate: {len(dataset)}\n")
        f.write(f"Dice mediu: {mean_dice:.4f}\n")
        f.write(f"IoU mediu: {mean_iou:.4f}\n")
        f.write(f"Recall tumoral mediu: {mean_recall * 100:.2f}%\n")
        f.write(f"Precision tumoral mediu: {mean_precision * 100:.2f}%\n")
        f.write(f"Imagini fără predicție: {no_prediction_count}\n")
        f.write(f"Imagini fără suprapunere: {no_overlap_count}\n\n")

        f.write("Performanță pe tip de tumoră:\n")

        for tumor_type, stats in per_class.items():
            f.write(
                f"{tumor_type}: "
                f"count={stats['count']} | "
                f"Dice={average(stats['dice']):.4f} | "
                f"IoU={average(stats['iou']):.4f} | "
                f"Recall={average(stats['recall']) * 100:.2f}% | "
                f"Precision={average(stats['precision']) * 100:.2f}% | "
                f"fără predicție={stats['no_prediction']} | "
                f"fără suprapunere={stats['no_overlap']}\n"
            )

    print()
    print(f"CSV salvat în: {CSV_PATH}")
    print(f"Rezumat salvat în: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
