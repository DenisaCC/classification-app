from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import random

from src.config import (
    TRAIN_DIR,
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    VALIDATION_SPLIT,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.03, 0.03),
            scale=(0.95, 1.05)
        ),
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform

def stratified_split_indices(targets, validation_split=0.15, seed=42):
    """
    Creează un split train/validation păstrând proporția claselor.
    """
    random.seed(seed)

    class_indices = {}
    for index, label in enumerate(targets):
        class_indices.setdefault(label, []).append(index)

    train_indices = []
    val_indices = []

    for label, indices in class_indices.items():
        random.shuffle(indices)

        val_count = int(len(indices) * validation_split)

        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    random.shuffle(train_indices)
    random.shuffle(val_indices)

    return train_indices, val_indices


def get_classification_dataloaders():
    train_transform, eval_transform = get_transforms()

    # Același folder train, dar cu transformări diferite pentru train și validation
    full_train_dataset_train_transform = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=train_transform
    )

    full_train_dataset_eval_transform = datasets.ImageFolder(
        root=TRAIN_DIR,
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        root=TEST_DIR,
        transform=eval_transform
    )

    train_indices, val_indices = stratified_split_indices(
        targets=full_train_dataset_train_transform.targets,
        validation_split=VALIDATION_SPLIT,
        seed=RANDOM_SEED
    )

    train_dataset = Subset(full_train_dataset_train_transform, train_indices)
    val_dataset = Subset(full_train_dataset_eval_transform, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    class_names = full_train_dataset_train_transform.classes

    print("Clase detectate:", class_names)
    print("Numar imagini train:", len(train_dataset))
    print("Numar imagini validation:", len(val_dataset))
    print("Numar imagini test:", len(test_dataset))

    return train_loader, val_loader, test_loader, class_names