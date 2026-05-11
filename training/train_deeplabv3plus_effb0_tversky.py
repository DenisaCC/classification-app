from pathlib import Path
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as TF

from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp


# =========================
# CONFIG
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_IMAGES_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "train" / "images"
TRAIN_MASKS_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "train" / "masks"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "deeplabv3plus_effb0_tversky_brisc_best.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "deeplabv3plus_effb0_tversky_brisc_last.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 25
VALIDATION_SPLIT = 0.15

ENCODER_NAME = "efficientnet-b0"
ENCODER_WEIGHTS = "imagenet"

ENCODER_LR = 1e-5
DECODER_LR = 1e-4
WEIGHT_DECAY = 1e-4

TVERSKY_ALPHA = 0.5
TVERSKY_BETA = 0.7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =========================
# SEED
# =========================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =========================
# DATASET
# =========================

class BrainTumorSegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, pairs=None, augment=False):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.augment = augment

        if pairs is not None:
            self.pairs = pairs
        else:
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
        print(f"Augmentări train: {self.augment}")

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

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            if random.random() < 0.3:
                angle = random.uniform(-10, 10)

                image = TF.rotate(
                    image,
                    angle,
                    interpolation=TF.InterpolationMode.BILINEAR,
                    fill=0,
                )

                mask = TF.rotate(
                    mask,
                    angle,
                    interpolation=TF.InterpolationMode.NEAREST,
                    fill=0,
                )

            if random.random() < 0.25:
                image = TF.adjust_gamma(
                    image,
                    gamma=random.uniform(0.8, 1.2),
                )

            if random.random() < 0.25:
                image = TF.adjust_contrast(
                    image,
                    contrast_factor=random.uniform(0.8, 1.2),
                )

        image = TF.to_tensor(image)

        # Important pentru encoder EfficientNet-B0 preantrenat pe ImageNet
        image = TF.normalize(
            image,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        )

        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        return image, mask


# =========================
# LOSS
# =========================

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.7, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        true_positive = (probs * targets).sum(dim=1)
        false_positive = (probs * (1 - targets)).sum(dim=1)
        false_negative = ((1 - probs) * targets).sum(dim=1)

        tversky_index = (
            (true_positive + self.smooth)
            / (
                true_positive
                + self.alpha * false_positive
                + self.beta * false_negative
                + self.smooth
            )
        )

        return 1.0 - tversky_index.mean()


class BCETverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.7):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta)

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        tversky_loss = self.tversky(logits, targets)

        return bce_loss + tversky_loss


# =========================
# METRICI
# =========================

def calculate_dice_iou(logits, targets, threshold=0.5, smooth=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()

    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)

    pred_sum = preds.sum(dim=1)
    target_sum = targets.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    iou = (intersection + smooth) / (pred_sum + target_sum - intersection + smooth)

    return dice.mean().item(), iou.mean().item()


# =========================
# TRAIN / VALIDARE
# =========================

def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0

    for images, masks in dataloader:
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        dice, iou = calculate_dice_iou(logits, masks, threshold=0.5)

        running_loss += loss.item()
        running_dice += dice
        running_iou += iou

    epoch_loss = running_loss / len(dataloader)
    epoch_dice = running_dice / len(dataloader)
    epoch_iou = running_iou / len(dataloader)

    return epoch_loss, epoch_dice, epoch_iou


def validate_one_epoch(model, dataloader, criterion):
    model.eval()

    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, masks)

            dice, iou = calculate_dice_iou(logits, masks, threshold=0.5)

            running_loss += loss.item()
            running_dice += dice
            running_iou += iou

    epoch_loss = running_loss / len(dataloader)
    epoch_dice = running_dice / len(dataloader)
    epoch_iou = running_iou / len(dataloader)

    return epoch_loss, epoch_dice, epoch_iou


# =========================
# MAIN
# =========================

def main():
    print(f"Device folosit: {DEVICE}")

    full_dataset = BrainTumorSegmentationDataset(
        images_dir=TRAIN_IMAGES_DIR,
        masks_dir=TRAIN_MASKS_DIR,
        augment=False,
    )

    all_pairs = full_dataset.pairs

    total_size = len(all_pairs)
    val_size = int(total_size * VALIDATION_SPLIT)
    train_size = total_size - val_size

    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(total_size, generator=generator).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_pairs = [all_pairs[i] for i in train_indices]
    val_pairs = [all_pairs[i] for i in val_indices]

    train_dataset = BrainTumorSegmentationDataset(
        images_dir=TRAIN_IMAGES_DIR,
        masks_dir=TRAIN_MASKS_DIR,
        pairs=train_pairs,
        augment=True,
    )

    val_dataset = BrainTumorSegmentationDataset(
        images_dir=TRAIN_IMAGES_DIR,
        masks_dir=TRAIN_MASKS_DIR,
        pairs=val_pairs,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    print()
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Batch size:    {BATCH_SIZE}")
    print(f"Epochs:        {EPOCHS}")
    print(f"Model:         DeepLabV3+ EfficientNet-B0")
    print(f"Encoder:       {ENCODER_NAME}")
    print(f"Weights:       {ENCODER_WEIGHTS}")
    print(f"Loss:          BCE + Tversky")
    print(f"Tversky alpha: {TVERSKY_ALPHA}")
    print(f"Tversky beta:  {TVERSKY_BETA}")
    print()

    model = smp.DeepLabV3Plus(
        encoder_name=ENCODER_NAME,
        encoder_weights=ENCODER_WEIGHTS,
        in_channels=3,
        classes=1,
        activation=None,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Parametri totali:      {total_params:,}")
    print(f"Parametri antrenabili: {trainable_params:,}")
    print()

    criterion = BCETverskyLoss(
        alpha=TVERSKY_ALPHA,
        beta=TVERSKY_BETA,
    )

    optimizer = optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": list(model.decoder.parameters()) + list(model.segmentation_head.parameters()),
                "lr": DECODER_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    best_val_dice = 0.0

    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")

        train_loss, train_dice, train_iou = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
        )

        val_loss, val_dice, val_iou = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
        )

        scheduler.step(val_dice)

        encoder_lr = optimizer.param_groups[0]["lr"]
        decoder_lr = optimizer.param_groups[1]["lr"]

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Dice: {train_dice:.4f} | "
            f"Train IoU: {train_iou:.4f}"
        )

        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Val Dice:   {val_dice:.4f} | "
            f"Val IoU:   {val_iou:.4f}"
        )

        print(f"Encoder LR: {encoder_lr:.8f}")
        print(f"Decoder LR: {decoder_lr:.8f}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice

            torch.save(model.state_dict(), MODEL_PATH)

            print(f"Model salvat: {MODEL_PATH}")
            print(f"Best Val Dice nou: {best_val_dice:.4f}")

        torch.save(model.state_dict(), LAST_MODEL_PATH)

        print("-" * 60)

    print()
    print("Antrenare DeepLabV3+ finalizată.")
    print(f"Cel mai bun Val Dice: {best_val_dice:.4f}")
    print(f"Cel mai bun model: {MODEL_PATH}")
    print(f"Ultimul model:      {LAST_MODEL_PATH}")


if __name__ == "__main__":
    main()