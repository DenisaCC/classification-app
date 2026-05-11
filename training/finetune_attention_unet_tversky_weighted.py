from pathlib import Path
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms.functional as TF

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.attention_unet import AttentionUNet


# =========================
# CONFIG
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_IMAGES_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "train" / "images"
TRAIN_MASKS_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "train" / "masks"

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

# Pornim de la cel mai bun model actual
PRETRAINED_MODEL_PATH = CHECKPOINT_DIR / "attention_unet_tversky_weighted_best.pth"

# Salvăm separat varianta cu hard-weighted sampler
MODEL_PATH = CHECKPOINT_DIR / "attention_unet_tversky_hardweighted_best.pth"
LAST_MODEL_PATH = CHECKPOINT_DIR / "attention_unet_tversky_hardweighted_last.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 10

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 1e-4
VALIDATION_SPLIT = 0.15

TVERSKY_ALPHA = 0.5
TVERSKY_BETA = 0.7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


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

            if random.random() < 0.35:
                angle = random.uniform(-12, 12)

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

            if random.random() < 0.35:
                image = TF.adjust_gamma(
                    image,
                    gamma=random.uniform(0.75, 1.35),
                )

            if random.random() < 0.35:
                image = TF.adjust_contrast(
                    image,
                    contrast_factor=random.uniform(0.75, 1.35),
                )

            if random.random() < 0.25:
                image = TF.adjust_brightness(
                    image,
                    brightness_factor=random.uniform(0.85, 1.15),
                )

        image = TF.to_tensor(image)

        if self.augment and random.random() < 0.20:
            noise = torch.randn_like(image) * 0.02
            image = torch.clamp(image + noise, 0.0, 1.0)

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
# HARD-WEIGHTED SAMPLING
# =========================

def get_mask_area_ratio(mask_path):
    mask = Image.open(mask_path).convert("L")
    mask_np = np.array(mask)

    mask_bin = mask_np > 0
    area_ratio = mask_bin.mean()

    return float(area_ratio)


def get_sample_weight(image_path, mask_path):
    """
    Greutăți:
    - glioma primește greutate mai mare
    - gl_ax_t1 primește greutate și mai mare
    - măștile foarte mici primesc greutate suplimentară
    """

    stem = image_path.stem.lower()
    parts = stem.split("_")

    is_glioma = "gl" in parts
    is_axial = "ax" in parts
    is_coronal = "co" in parts
    is_sagittal = "sa" in parts
    is_t1 = "t1" in parts

    weight = 1.0

    if is_glioma:
        weight *= 2.0

    if is_glioma and is_axial and is_t1:
        weight *= 2.2

    elif is_glioma and is_coronal and is_t1:
        weight *= 1.6

    elif is_glioma and is_sagittal and is_t1:
        weight *= 1.4

    area_ratio = get_mask_area_ratio(mask_path)

    if area_ratio < 0.005:
        weight *= 2.5
    elif area_ratio < 0.010:
        weight *= 2.0
    elif area_ratio < 0.020:
        weight *= 1.5

    # Evităm greutăți exagerat de mari
    weight = min(weight, 8.0)

    return weight


def build_weighted_sampler(train_pairs):
    weights = []

    for image_path, mask_path in train_pairs:
        weights.append(get_sample_weight(image_path, mask_path))

    weights_tensor = torch.DoubleTensor(weights)

    print()
    print("Weighted sampler:")
    print(f"Greutate minimă: {weights_tensor.min().item():.2f}")
    print(f"Greutate maximă: {weights_tensor.max().item():.2f}")
    print(f"Greutate medie:  {weights_tensor.mean().item():.2f}")

    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(weights_tensor),
        replacement=True,
    )

    return sampler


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

    train_sampler = build_weighted_sampler(train_pairs)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        shuffle=False,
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
    print(f"Image size:    {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch size:    {BATCH_SIZE}")
    print(f"Epochs:        {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay:  {WEIGHT_DECAY}")
    print("Training mode: hard-weighted fine-tuning 224x224")
    print(f"Loss:          BCE + Tversky")
    print(f"Tversky alpha: {TVERSKY_ALPHA}")
    print(f"Tversky beta:  {TVERSKY_BETA}")
    print()

    model = AttentionUNet(
        in_channels=3,
        out_channels=1,
        base_channels=32,
    ).to(DEVICE)

    if PRETRAINED_MODEL_PATH.exists():
        state_dict = torch.load(PRETRAINED_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(f"Model inițial încărcat din: {PRETRAINED_MODEL_PATH}")
    else:
        print(f"Atenție: nu există checkpoint inițial: {PRETRAINED_MODEL_PATH}")
        print("Modelul va porni de la zero.")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print()
    print(f"Parametri totali:      {total_params:,}")
    print(f"Parametri antrenabili: {trainable_params:,}")
    print()

    criterion = BCETverskyLoss(
        alpha=TVERSKY_ALPHA,
        beta=TVERSKY_BETA,
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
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

        current_lr = optimizer.param_groups[0]["lr"]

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

        print(f"Learning rate: {current_lr:.8f}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice

            torch.save(model.state_dict(), MODEL_PATH)

            print(f"Model salvat: {MODEL_PATH}")
            print(f"Best Val Dice nou: {best_val_dice:.4f}")

        torch.save(model.state_dict(), LAST_MODEL_PATH)

        print("-" * 60)

    print()
    print("Hard-weighted fine-tuning finalizat.")
    print(f"Cel mai bun Val Dice: {best_val_dice:.4f}")
    print(f"Cel mai bun model: {MODEL_PATH}")
    print(f"Ultimul model:      {LAST_MODEL_PATH}")


if __name__ == "__main__":
    main()