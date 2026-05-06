from PIL import Image
import torch

from src.config import DEVICE
from src.transforms_utils import get_transforms


def predict_image(model, image_path, class_names, model_name):
    """
    Primește o cale către imagine și returnează predicția modelului.
    """
    _, eval_transforms = get_transforms(model_name)

    image = Image.open(image_path).convert("RGB")
    image_tensor = eval_transforms(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_percent = confidence.item() * 100

    return predicted_class, confidence_percent, probabilities.squeeze().cpu().tolist()