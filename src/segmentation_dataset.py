from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode

from src.config import (
    SEGMENTATION_TRAIN_IMAGES_DIR,
    SEGMENTATION_TRAIN_MASKS_DIR,
    SEGMENTATION_TEST_IMAGES_DIR,
    SEGMENTATION_TEST_MASKS_DIR,
    IMAGE_SIZE,
    VALIDATION_SPLIT,
    RANDOM_SEED,
    NUM_WORKERS,
)


class BrainTumorSegmentationDataset(Dataset):
    """
    Dataset pentru segmentare binară tumoră cerebrală.

    Pentru train se pot aplica augmentări ușoare sincronizate
    pe imagine și mască. Pentru validation/test nu se aplică augmentări.
    """

    def __init__(
        self,
        images_dir,
        masks_dir,
        image_size=IMAGE_SIZE,
        return_paths=False,
        is_train=False,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.return_paths = return_paths
        self.is_train = is_train

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Folderul de imagini nu există: {self.images_dir}")

        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Folderul de măști nu există: {self.masks_dir}")

        self.image_paths = []
        self.image_paths.extend(sorted(self.images_dir.glob("*.jpg")))
        self.image_paths.extend(sorted(self.images_dir.glob("*.jpeg")))
        self.image_paths.extend(sorted(self.images_dir.glob("*.png")))

        if len(self.image_paths) == 0:
            raise RuntimeError(f"Nu au fost găsite imagini în: {self.images_dir}")

        self.samples = []

        for image_path in self.image_paths:
            mask_path = self._find_mask_for_image(image_path)

            if mask_path is None:
                raise FileNotFoundError(
                    f"Nu există mască pentru imaginea: {image_path.name}\n"
                    f"Am căutat în folderul: {self.masks_dir}"
                )

            self.samples.append((image_path, mask_path))

        print(f"Dataset creat: {self.images_dir}")
        print(f"Număr perechi imagine-mască: {len(self.samples)}")
        print(f"Augmentări train: {self.is_train}")

    def _find_mask_for_image(self, image_path):
        possible_extensions = [".png", ".jpg", ".jpeg"]

        for extension in possible_extensions:
            candidate = self.masks_dir / f"{image_path.stem}{extension}"
            if candidate.exists():
                return candidate

        return None

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def normalize_image(image_tensor):
        mean = image_tensor.mean()
        std = image_tensor.std() + 1e-6
        return (image_tensor - mean) / std

    def apply_augmentations(self, image, mask):
        """
        Augmentări ușoare.
        Geometricele se aplică sincronizat pe imagine și mască.
        Intensitatea se aplică doar pe imagine.
        """

        # Flip orizontal
        if torch.rand(1).item() < 0.5:
            image = F.hflip(image)
            mask = F.hflip(mask)

        # Rotație mică ±10 grade
        if torch.rand(1).item() < 0.5:
            angle = torch.empty(1).uniform_(-10, 10).item()

            image = F.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )

            mask = F.rotate(
                mask,
                angle,
                interpolation=InterpolationMode.NEAREST,
                fill=0,
            )

        # Brightness ușor
        if torch.rand(1).item() < 0.4:
            brightness_factor = torch.empty(1).uniform_(0.9, 1.1).item()
            image = F.adjust_brightness(image, brightness_factor)

        # Contrast ușor
        if torch.rand(1).item() < 0.4:
            contrast_factor = torch.empty(1).uniform_(0.9, 1.1).item()
            image = F.adjust_contrast(image, contrast_factor)

        return image, mask

    def __getitem__(self, idx):
        image_path, mask_path = self.samples[idx]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = F.resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
        )

        mask = F.resize(
            mask,
            self.image_size,
            interpolation=InterpolationMode.NEAREST,
        )

        if self.is_train:
            image, mask = self.apply_augmentations(image, mask)

        image = F.to_tensor(image)
        mask = F.to_tensor(mask)

        mask = (mask > 0).float()

        # Noise foarte mic doar la train
        if self.is_train and torch.rand(1).item() < 0.3:
            noise = torch.randn_like(image) * 0.01
            image = (image + noise).clamp(0.0, 1.0)

        image = self.normalize_image(image)

        if self.return_paths:
            return image, mask, image_path.name, mask_path.name

        return image, mask


def get_segmentation_dataloaders(
    batch_size=4,
    image_size=IMAGE_SIZE,
    val_split=VALIDATION_SPLIT,
    return_paths=False,
    use_augmentation=False,
):
    """
    Creează DataLoader-ele:
        train: din train/images + train/masks
        val: split din train, fără augmentări
        test: test/images + test/masks, fără augmentări

    Dacă use_augmentation=True, augmentările se aplică doar pe train.
    """

    train_full_aug = BrainTumorSegmentationDataset(
        images_dir=SEGMENTATION_TRAIN_IMAGES_DIR,
        masks_dir=SEGMENTATION_TRAIN_MASKS_DIR,
        image_size=image_size,
        return_paths=return_paths,
        is_train=use_augmentation,
    )

    train_full_clean = BrainTumorSegmentationDataset(
        images_dir=SEGMENTATION_TRAIN_IMAGES_DIR,
        masks_dir=SEGMENTATION_TRAIN_MASKS_DIR,
        image_size=image_size,
        return_paths=return_paths,
        is_train=False,
    )

    test_dataset = BrainTumorSegmentationDataset(
        images_dir=SEGMENTATION_TEST_IMAGES_DIR,
        masks_dir=SEGMENTATION_TEST_MASKS_DIR,
        image_size=image_size,
        return_paths=return_paths,
        is_train=False,
    )

    dataset_size = len(train_full_aug)
    val_size = int(dataset_size * val_split)
    train_size = dataset_size - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    indices = torch.randperm(dataset_size, generator=generator).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(train_full_aug, train_indices)
    val_dataset = Subset(train_full_clean, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader