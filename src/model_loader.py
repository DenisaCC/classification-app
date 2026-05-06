import torch

from src.config import DEVICE
from src.models import build_model


def load_trained_model(checkpoint_path):
    """
    Încarcă un model antrenat din checkpoint.

    Checkpoint-ul trebuie să conțină:
    - model_name
    - num_classes
    - class_names
    - state_dict
    """
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model_name = checkpoint["model_name"]
    num_classes = checkpoint["num_classes"]
    class_names = checkpoint["class_names"]

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
    )

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(DEVICE)
    model.eval()

    return model, class_names, model_name