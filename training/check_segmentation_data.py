from pathlib import Path

import matplotlib.pyplot as plt

from src.config import OUTPUTS_DIR
from src.segmentation_dataset import get_segmentation_dataloaders


OUTPUT_DIR = OUTPUTS_DIR / "segmentation_data_check"
NUM_IMAGES = 40


def image_for_display(image_tensor):
    image = image_tensor.cpu().permute(1, 2, 0)

    image_min = image.min()
    image_max = image.max()

    image = (image - image_min) / (image_max - image_min + 1e-6)

    return image.numpy()


def save_sample(image_tensor, mask_tensor, image_name, mask_name, index):
    image = image_for_display(image_tensor)
    mask = mask_tensor.squeeze(0).cpu().numpy()

    mask_pixels = int(mask.sum())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Imagine RMN")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title(f"Masca reală | pixeli={mask_pixels}")
    axes[1].axis("off")

    axes[2].imshow(image)
    axes[2].imshow(mask, alpha=0.45, cmap="Reds")
    axes[2].set_title("Overlay mască reală")
    axes[2].axis("off")

    plt.suptitle(f"Image: {image_name} | Mask: {mask_name}")
    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{index:03d}_{image_name}.png"
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = get_segmentation_dataloaders(
        batch_size=1,
        return_paths=True,
    )

    print(f"Batch-uri train: {len(train_loader)}")
    print(f"Batch-uri val:   {len(val_loader)}")
    print(f"Batch-uri test:  {len(test_loader)}")

    saved = 0

    print("\nSalvez exemple din TEST...")

    for images, masks, image_names, mask_names in test_loader:
        save_sample(
            image_tensor=images[0],
            mask_tensor=masks[0],
            image_name=image_names[0],
            mask_name=mask_names[0],
            index=saved + 1,
        )

        saved += 1

        if saved >= NUM_IMAGES:
            break

    print(f"\nSalvate {saved} imagini în: {OUTPUT_DIR}")
    print("Verifică manual dacă overlay-ul roșu cade peste tumoră.")


if __name__ == "__main__":
    main()