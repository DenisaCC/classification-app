import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

from config import (
    TRAIN_DIR, TEST_DIR, IMAGE_SIZE, BATCH_SIZE,
    IMAGENET_MEAN, IMAGENET_STD, NUM_WORKERS
)


def get_transforms(use_augmentation=True):
    """Returnează transformările pentru train și test."""

    if use_augmentation:
        train_transforms = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05)
            ),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        train_transforms = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    test_transforms = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transforms, test_transforms


def get_datasets(use_augmentation=True):
    """Încarcă dataset-urile train și test."""
    train_transforms, test_transforms = get_transforms(use_augmentation)

    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transforms)
    test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transforms)

    return train_dataset, test_dataset


def get_dataloaders(use_augmentation=True, val_split=0.1):
    """
    Returnează DataLoader-ele pentru train, validation și test.

    Args:
        use_augmentation: Aplică augmentare pe train
        val_split: Procentul din train folosit pentru validation
    """
    train_dataset, test_dataset = get_datasets(use_augmentation)

    # Split train în train + validation
    val_size = int(len(train_dataset) * val_split)
    train_size = len(train_dataset) - val_size

    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'train_dataset': train_dataset,
        'test_dataset': test_dataset,
        'classes': train_dataset.classes,
        'num_classes': len(train_dataset.classes)
    }


def main():
    """Test rapid al pipeline-ului de date."""
    data = get_dataloaders()

    print("=" * 50)
    print("VERIFICARE PIPELINE DATE")
    print("=" * 50)

    print(f"\nClase detectate: {data['classes']}")
    print(f"Număr clase: {data['num_classes']}")
    print(f"\nTotal imagini train: {len(data['train_dataset'])}")
    print(f"Total imagini test: {len(data['test_dataset'])}")
    print(f"\nBatch-uri train: {len(data['train'])}")
    print(f"Batch-uri validation: {len(data['val'])}")
    print(f"Batch-uri test: {len(data['test'])}")

    # Verifică un batch
    images, labels = next(iter(data['train']))
    print(f"\nShape batch imagini: {images.shape}")
    print(f"Shape batch etichete: {labels.shape}")
    print(f"Range valori: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Mean per channel: {images.mean(dim=(0, 2, 3))}")


if __name__ == "__main__":
    main()
