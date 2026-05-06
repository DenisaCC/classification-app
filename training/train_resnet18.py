import torch.nn as nn
import torch.optim as optim

from src.config import RESNET18_MODEL_PATH, BATCH_SIZE
from src.data_utils import create_data_loaders
from src.models import build_model
from src.train_utils import train_model
from src.transforms_utils import get_transforms


MODEL_NAME = "resnet18"
EPOCHS = 13
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4
FREEZE_EPOCHS = 2


def freeze_backbone(model):
    """
    Inițial înghețăm backbone-ul ResNet18 și antrenăm doar layer-ul final.
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.fc.parameters():
        param.requires_grad = True


def build_initial_optimizer_and_scheduler(model):
    optimizer = optim.AdamW(
        model.fc.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.5,
    )

    return optimizer, scheduler


def unfreeze_and_rebuild_optimizer(model):
    """
    După câteva epoci, dezghețăm tot modelul pentru fine-tuning.
    Folosim learning rate mai mic ca să nu stricăm greutățile pretrained.
    """
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE * 0.1,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.5,
    )

    return optimizer, scheduler


def main():
    train_transforms, eval_transforms = get_transforms(MODEL_NAME)

    train_loader, val_loader, test_loader, class_names = create_data_loaders(
        train_transform=train_transforms,
        eval_transform=eval_transforms,
        batch_size=BATCH_SIZE,
    )

    num_classes = len(class_names)

    model = build_model(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        pretrained=True,
    )

    freeze_backbone(model)

    criterion = nn.CrossEntropyLoss()

    optimizer, scheduler = build_initial_optimizer_and_scheduler(model)

    train_model(
        model=model,
        model_name=MODEL_NAME,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=class_names,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=EPOCHS,
        checkpoint_path=RESNET18_MODEL_PATH,
        freeze_epochs=FREEZE_EPOCHS,
        unfreeze_callback=unfreeze_and_rebuild_optimizer,
    )


if __name__ == "__main__":
    main()