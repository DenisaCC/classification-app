from pathlib import Path

import torch
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report

from src.config import DEVICE


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def evaluate_model(model, data_loader, criterion=None):
    model.eval()

    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            if criterion is not None:
                loss = criterion(outputs, labels)
                running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100 * correct / total if total > 0 else 0
    avg_loss = running_loss / len(data_loader) if criterion is not None else None

    return avg_loss, accuracy


def evaluate_model_detailed(model, data_loader, class_names):
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = outputs.max(1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    cm = confusion_matrix(all_labels, all_predictions)

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4,
    )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)


def save_checkpoint(
    path: Path,
    model,
    model_name: str,
    class_names,
    epoch: int,
    best_val_acc: float,
):
    checkpoint = {
        "model_name": model_name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "state_dict": model.state_dict(),
    }

    torch.save(checkpoint, path)


def train_model(
    model,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    class_names,
    criterion,
    optimizer,
    scheduler,
    epochs: int,
    checkpoint_path: Path,
    freeze_epochs: int = 0,
    unfreeze_callback=None,
):
    model = model.to(DEVICE)
    best_val_acc = 0.0

    total_params, trainable_params = count_parameters(model)

    print(f"Model: {model_name}")
    print(f"Clase: {class_names}")
    print(f"Device: {DEVICE}")
    print(f"Parametri antrenabili: {trainable_params:,} / {total_params:,}")

    for epoch in range(epochs):
        if freeze_epochs > 0 and epoch == freeze_epochs and unfreeze_callback is not None:
            print("\n→ Unfreeze backbone pentru fine-tuning complet")

            optimizer, scheduler = unfreeze_callback(model)

            total_params, trainable_params = count_parameters(model)
            print(
                f"Parametri antrenabili după unfreeze: "
                f"{trainable_params:,} / {total_params:,}"
            )

        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = optimizer.param_groups[0]["lr"]

        train_loss = running_loss / len(train_loader)
        val_loss, val_acc = evaluate_model(model, val_loader, criterion)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            save_checkpoint(
                path=checkpoint_path,
                model=model,
                model_name=model_name,
                class_names=class_names,
                epoch=epoch + 1,
                best_val_acc=best_val_acc,
            )

            print(f"  → Salvat model nou cu Val Acc: {val_acc:.2f}%")

    print(f"\nAntrenare completă. Best validation accuracy: {best_val_acc:.2f}%")

    print("\nEvaluare finală pe Test...")

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])

    test_loss, test_acc = evaluate_model(model, test_loader, criterion)

    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

    evaluate_model_detailed(
        model=model,
        data_loader=test_loader,
        class_names=class_names,
    )

    return model