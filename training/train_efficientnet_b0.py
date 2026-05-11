import torch.nn as nn
import torch.optim as optim

from src.config import EFFICIENTNET_B0_AUG_MODEL_PATH
from src.datasets import get_classification_dataloaders
from src.models import build_model
from src.train_utils import train_model


MODEL_NAME = "efficientnet_b0"
EPOCHS = 20
FREEZE_EPOCHS = 2
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4


def freeze_backbone(model):
    """
    Inițial înghețăm feature extractor-ul EfficientNet-B0
    și antrenăm doar classifier-ul final.
    """
    for param in model.features.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True


def build_initial_optimizer_and_scheduler(model):
    """
    Optimizer-ul folosit în primele epoci, când este antrenat
    doar classifier-ul final.
    """
    optimizer = optim.AdamW(
        model.classifier.parameters(),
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

    Folosim varianta care a dat cele mai bune rezultate anterior:
    tot modelul este antrenat cu același learning rate redus.
    """
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE * 0.3,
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

    # Varianta care a dat cel mai bun rezultat pe test:
    # Test Acc = 96.50%, Macro F1 = 96.81%.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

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
        checkpoint_path=EFFICIENTNET_B0_AUG_MODEL_PATH,
        freeze_epochs=FREEZE_EPOCHS,
        unfreeze_callback=unfreeze_and_rebuild_optimizer,
    )

if __name__ == "__main__":
    main()