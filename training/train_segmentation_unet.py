import time
from pathlib import Path

import torch
import torch.optim as optim

from src.config import (
    DEVICE,
    CHECKPOINT_DIR,
    UNET_SEGMENTATION_MODEL_PATH,
)
from src.segmentation_dataset import get_segmentation_dataloaders
from src.segmentation_models import build_unet
from src.segmentation_train_utils import (
    BCEDiceLoss,
    train_one_epoch,
    validate_one_epoch,
)


EPOCHS = 15
BATCH_SIZE = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5
THRESHOLD = 0.5


def save_model_safely(model, path):
    """
    Salvează modelul fără să corupă checkpoint-ul.
    Întâi scrie într-un fișier temporar, apoi îl înlocuiește pe cel final.
    """
    path = Path(path)
    temp_path = path.with_suffix(".tmp.pth")

    torch.save(model.state_dict(), temp_path)
    temp_path.replace(path)


def main():
    print(f"Device folosit: {DEVICE}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_segmentation_dataloaders(
        batch_size=BATCH_SIZE,
        return_paths=False,
    )

    print(f"Batch-uri train: {len(train_loader)}")
    print(f"Batch-uri val:   {len(val_loader)}")
    print(f"Batch-uri test:  {len(test_loader)}")

    model = build_unet().to(DEVICE)

    criterion = BCEDiceLoss(
        bce_weight=0.3,
        dice_weight=0.7,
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
        patience=2,
        min_lr=1e-6,
    )

    best_val_dice_tumor = 0.0
    patience_counter = 0

    print("\nÎncepe antrenarea U-Net clean baseline...\n")

    for epoch in range(EPOCHS):
        start_time = time.time()

        print(f"Epoca [{epoch + 1}/{EPOCHS}] | LR: {optimizer.param_groups[0]['lr']:.2e}")

        train_loss, train_dice_all, train_dice_tumor = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=DEVICE,
            threshold=THRESHOLD,
        )

        val_loss, val_dice_all, val_dice_tumor = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=DEVICE,
            threshold=THRESHOLD,
        )

        scheduler.step(val_dice_tumor)

        epoch_time = time.time() - start_time

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Dice all: {train_dice_all:.4f} | "
            f"Train Dice tumor: {train_dice_tumor:.4f}"
        )

        print(
            f"Val Loss:   {val_loss:.4f} | "
            f"Val Dice all:   {val_dice_all:.4f} | "
            f"Val Dice tumor: {val_dice_tumor:.4f}"
        )

        print(f"Timp epocă: {epoch_time / 60:.2f} minute")

        if val_dice_tumor > best_val_dice_tumor:
            best_val_dice_tumor = val_dice_tumor
            patience_counter = 0

            save_model_safely(
                model=model,
                path=UNET_SEGMENTATION_MODEL_PATH,
            )

            print(f"✓ Model salvat. Best Val Dice tumor: {best_val_dice_tumor:.4f}")
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping la epoca {epoch + 1}.")
            break

        print("-" * 70)

    print("\nAntrenarea s-a terminat.")
    print(f"Best Val Dice tumor: {best_val_dice_tumor:.4f}")
    print(f"Model salvat în: {UNET_SEGMENTATION_MODEL_PATH}")


if __name__ == "__main__":
    main()