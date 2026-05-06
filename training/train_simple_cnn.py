import torch.nn as nn
import torch.optim as optim

from src.config import SIMPLE_CNN_MODEL_PATH, BATCH_SIZE
from src.data_utils import create_data_loaders
from src.models import build_model
from src.train_utils import train_model
from src.transforms_utils import get_transforms


MODEL_NAME = "simple_cnn"
EPOCHS = 10
LEARNING_RATE = 0.001


def main():
    train_transforms, test_transforms = get_transforms(MODEL_NAME)

    train_loader, val_loader, test_loader, class_names = create_data_loaders(
        train_transform=train_transforms,
        eval_transform=test_transforms,
        batch_size=BATCH_SIZE,
    )

    num_classes = len(class_names)

    model = build_model(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        pretrained=False,
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.5,
    )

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
        checkpoint_path=SIMPLE_CNN_MODEL_PATH,
    )


if __name__ == "__main__":
    main()