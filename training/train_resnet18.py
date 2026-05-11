import torch.nn as nn
import torch.optim as optim

from src.datasets import get_classification_dataloaders
from src.models import build_model
from src.train_utils import train_model
from src.config import RESNET18_AUG_MODEL_PATH


MODEL_NAME = "resnet18"

EPOCHS = 15
FREEZE_EPOCHS = 2
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05


def freeze_backbone(model):
    """
    Inițial înghețăm backbone-ul ResNet18 și antrenăm doar layer-ul final.
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.fc.parameters():
        param.requires_grad = True


def build_initial_optimizer_and_scheduler(model):
    """
    În primele epoci se antrenează doar stratul final fully connected.
    """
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
    După câteva epoci, dezghețăm tot modelul pentru fine-tuning complet.
    Folosim un learning rate mai mic pentru a adapta greutățile preantrenate
    fără să le modificăm prea agresiv.
    """
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE * 0.2,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.5,
    )

    return optimizer, scheduler


def main():
    train_loader, val_loader, test_loader, class_names = get_classification_dataloaders()

    num_classes = len(class_names)

    model = build_model(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        pretrained=True,
    )

    freeze_backbone(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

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
        checkpoint_path=RESNET18_AUG_MODEL_PATH,
        freeze_epochs=FREEZE_EPOCHS,
        unfreeze_callback=unfreeze_and_rebuild_optimizer,
    )


if __name__ == "__main__":
    main()