import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.config import (
    TRAIN_DIR,
    TEST_DIR,
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    VALIDATION_SPLIT,
)


def create_data_loaders(
    train_transform,
    eval_transform,
    batch_size: int = BATCH_SIZE,
):
    """
    Creează train_loader, val_loader și test_loader.

    Validation este luat automat din Train.
    Nu ai nevoie de folder separat Validation.
    """

    pin_memory = torch.cuda.is_available()

    train_dataset_full = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=train_transform,
    )

    val_dataset_full = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=eval_transform,
    )

    dataset_size = len(train_dataset_full)

    indices = torch.randperm(
        dataset_size,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    ).tolist()

    val_size = int(dataset_size * VALIDATION_SPLIT)

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)

    test_dataset = datasets.ImageFolder(
        root=TEST_DIR,
        transform=eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
    )

    class_names = train_dataset_full.classes

    return train_loader, val_loader, test_loader, class_names