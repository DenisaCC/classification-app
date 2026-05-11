import argparse
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode

from src.config import DEVICE, IMAGE_SIZE, OUTPUTS_DIR, UNET_SEGMENTATION_MODEL_PATH
from src.segmentation_models import build_unet


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def normalize_image(image_tensor):
    mean = image_tensor.mean()
    std = image_tensor.std() + 1e-6
    return (image_tensor - mean) / std


def prepare_image(image_path):
    image_pil = Image.open(image_path).convert("RGB")

    image_resized = F.resize(
        image_pil,
        IMAGE_SIZE,
        interpolation=InterpolationMode.BILINEAR,
    )

    image_tensor = F.to_tensor(image_resized)
    image_tensor = normalize_image(image_tensor)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def prepare_mask(mask_path):
    mask_pil = Image.open(mask_path).convert("L")

    mask_resized = F.resize(
        mask_pil,
        IMAGE_SIZE,
        interpolation=InterpolationMode.NEAREST,
    )

    mask_tensor = F.to_tensor(mask_resized)
    mask_tensor = (mask_tensor > 0).float()

    return mask_tensor


def image_for_display(image_tensor):
    image = image_tensor.detach().cpu().squeeze(0).permute(1, 2, 0)
    image = (image - image.min()) / (image.max() - image.min() + 1e-6)
    return image.numpy()


def create_colored_overlay(image_np, mask_np, color=(1.0, 0.45, 0.0), alpha=0.75):
    """
    Creează overlay colorat peste imagine.

    image_np: imagine RGB în interval [0, 1], shape [H, W, 3]
    mask_np: mască binară, shape [H, W]

    color=(1.0, 0.45, 0.0) -> portocaliu puternic
    alpha=0.75 -> intensitatea culorii peste imagine
    """
    overlay = image_np.copy()
    mask_bool = mask_np > 0

    color_np = np.array(color, dtype=np.float32)

    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool]
        + alpha * color_np
    )

    return overlay


def find_mask_for_image(image_path, mask_folder):
    if mask_folder is None:
        return None

    mask_folder = Path(mask_folder)

    for extension in IMAGE_EXTENSIONS:
        candidate = mask_folder / f"{image_path.stem}{extension}"
        if candidate.exists():
            return candidate

    return None


def collect_images(image_path=None, folder_path=None, limit=None):
    if image_path is not None:
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Imaginea nu există: {image_path}")

        return [image_path]

    if folder_path is not None:
        folder_path = Path(folder_path)

        if not folder_path.exists():
            raise FileNotFoundError(f"Folderul nu există: {folder_path}")

        image_paths = []

        for extension in IMAGE_EXTENSIONS:
            image_paths.extend(sorted(folder_path.glob(f"*{extension}")))

        if limit is not None:
            image_paths = image_paths[:limit]

        if len(image_paths) == 0:
            raise RuntimeError(f"Nu au fost găsite imagini în folderul: {folder_path}")

        return image_paths

    raise ValueError("Trebuie să dai fie --image, fie --folder.")


def save_prediction(
    image_tensor,
    prob_mask,
    pred_mask,
    image_name,
    output_path,
    threshold,
    true_mask=None,
):
    image_np = image_for_display(image_tensor)
    prob_np = prob_mask.detach().cpu().squeeze().numpy()
    pred_np = pred_mask.detach().cpu().squeeze().numpy()

    pred_overlay = create_colored_overlay(
        image_np=image_np,
        mask_np=pred_np,
        color=(1.0, 0.45, 0.0),  # portocaliu puternic
        alpha=0.75,
    )

    if true_mask is not None:
        true_np = true_mask.detach().cpu().squeeze().numpy()

        fig, axes = plt.subplots(1, 5, figsize=(18, 4))

        axes[0].imshow(image_np)
        axes[0].set_title("Imagine RMN")
        axes[0].axis("off")

        axes[1].imshow(true_np, cmap="gray")
        axes[1].set_title("Masca reală")
        axes[1].axis("off")

        axes[2].imshow(prob_np, cmap="inferno")
        axes[2].set_title("Probabilitate model")
        axes[2].axis("off")

        axes[3].imshow(pred_np, cmap="gray")
        axes[3].set_title(f"Predicție > {threshold}")
        axes[3].axis("off")

        axes[4].imshow(pred_overlay)
        axes[4].set_title("Overlay predicție")
        axes[4].axis("off")

    else:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(image_np)
        axes[0].set_title("Imagine RMN")
        axes[0].axis("off")

        axes[1].imshow(prob_np, cmap="inferno")
        axes[1].set_title("Probabilitate model")
        axes[1].axis("off")

        axes[2].imshow(pred_np, cmap="gray")
        axes[2].set_title(f"Predicție > {threshold}")
        axes[2].axis("off")

        axes[3].imshow(pred_overlay)
        axes[3].set_title("Overlay predicție")
        axes[3].axis("off")

    plt.suptitle(image_name)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--image", type=str, default=None, help="Path către o singură imagine.")
    parser.add_argument("--folder", type=str, default=None, help="Path către un folder cu imagini.")
    parser.add_argument("--mask-folder", type=str, default=None, help="Opțional: folder cu măștile reale.")
    parser.add_argument("--threshold", type=float, default=0.2, help="Pragul pentru masca binară.")
    parser.add_argument("--limit", type=int, default=None, help="Număr maxim de imagini procesate din folder.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUTS_DIR / "segmentation_predictions_custom"),
        help="Folderul unde se salvează predicțiile.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(
        image_path=args.image,
        folder_path=args.folder,
        limit=args.limit,
    )

    print(f"Device folosit: {DEVICE}")
    print(f"Model: {UNET_SEGMENTATION_MODEL_PATH}")
    print(f"Threshold: {args.threshold}")
    print(f"Număr imagini de procesat: {len(image_paths)}")
    print(f"Output: {output_dir}")

    model = build_unet().to(DEVICE)
    model.load_state_dict(
        torch.load(
            UNET_SEGMENTATION_MODEL_PATH,
            map_location=DEVICE,
        )
    )
    model.eval()

    with torch.no_grad():
        for index, image_path in enumerate(image_paths, start=1):
            image_tensor = prepare_image(image_path).to(DEVICE)

            logits = model(image_tensor)
            prob_mask = torch.sigmoid(logits)
            pred_mask = (prob_mask > args.threshold).float()

            mask_path = find_mask_for_image(image_path, args.mask_folder)

            true_mask = None
            if mask_path is not None:
                true_mask = prepare_mask(mask_path)

            output_path = output_dir / f"{index:03d}_{image_path.stem}_prediction.png"

            save_prediction(
                image_tensor=image_tensor,
                prob_mask=prob_mask,
                pred_mask=pred_mask,
                image_name=image_path.name,
                output_path=output_path,
                threshold=args.threshold,
                true_mask=true_mask,
            )

            print(
                f"[{index}/{len(image_paths)}] {image_path.name} | "
                f"pred_px={int(pred_mask.sum().item())} | "
                f"max_prob={float(prob_mask.max().item()):.4f}"
            )

    print(f"\nGata. Predicțiile sunt în:")
    print(output_dir)


if __name__ == "__main__":
    main()