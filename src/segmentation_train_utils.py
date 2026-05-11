import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice Loss pentru segmentare binară.
    Primește logits, nu probabilități.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        probs = probs.reshape(probs.size(0), -1)
        targets = targets.reshape(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """
    BCEWithLogitsLoss + DiceLoss.
    Mai stabil decât Dice simplu.
    """

    def __init__(self, bce_weight=0.3, dice_weight=0.7):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def calculate_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    """
    Calculează Dice și IoU.

    Separă:
        - toate imaginile
        - imaginile cu tumoră
        - imaginile fără tumoră

    Motiv:
        Dice general poate fi fals bun dacă sunt multe imagini fără tumoră.
    """

    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds_flat = preds.reshape(preds.size(0), -1)
    targets_flat = targets.reshape(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)

    pred_sum = preds_flat.sum(dim=1)
    target_sum = targets_flat.sum(dim=1)

    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)

    union = pred_sum + target_sum - intersection
    iou = (intersection + smooth) / (union + smooth)

    tumor_cases = target_sum > 0
    empty_cases = target_sum == 0

    metrics = {
        "dice_all": dice.mean().item(),
        "iou_all": iou.mean().item(),
        "num_cases": targets.size(0),
        "num_tumor_cases": int(tumor_cases.sum().item()),
        "num_empty_cases": int(empty_cases.sum().item()),
    }

    if tumor_cases.any():
        metrics["dice_tumor"] = dice[tumor_cases].mean().item()
        metrics["iou_tumor"] = iou[tumor_cases].mean().item()
    else:
        metrics["dice_tumor"] = None
        metrics["iou_tumor"] = None

    if empty_cases.any():
        metrics["dice_empty"] = dice[empty_cases].mean().item()
        metrics["iou_empty"] = iou[empty_cases].mean().item()
    else:
        metrics["dice_empty"] = None
        metrics["iou_empty"] = None

    return metrics


def train_one_epoch(model, dataloader, criterion, optimizer, device, threshold=0.5):
    model.train()

    total_loss = 0.0
    total_dice_all = 0.0
    total_dice_tumor = 0.0

    tumor_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch[0].to(device)
        masks = batch[1].to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, masks)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        metrics = calculate_metrics(
            logits=logits.detach(),
            targets=masks,
            threshold=threshold,
        )

        total_loss += loss.item()
        total_dice_all += metrics["dice_all"]

        if metrics["dice_tumor"] is not None:
            total_dice_tumor += metrics["dice_tumor"]
            tumor_batches += 1

        if (batch_idx + 1) % 50 == 0:
            dice_tumor_text = (
                f"{metrics['dice_tumor']:.4f}"
                if metrics["dice_tumor"] is not None
                else "N/A"
            )

            print(
                f"Batch [{batch_idx + 1}/{len(dataloader)}] "
                f"Loss: {loss.item():.4f} | "
                f"Dice all: {metrics['dice_all']:.4f} | "
                f"Dice tumor: {dice_tumor_text}"
            )

    avg_loss = total_loss / len(dataloader)
    avg_dice_all = total_dice_all / len(dataloader)
    avg_dice_tumor = total_dice_tumor / tumor_batches if tumor_batches > 0 else 0.0

    return avg_loss, avg_dice_all, avg_dice_tumor


def validate_one_epoch(model, dataloader, criterion, device, threshold=0.5):
    model.eval()

    total_loss = 0.0
    total_dice_all = 0.0
    total_dice_tumor = 0.0

    tumor_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch[0].to(device)
            masks = batch[1].to(device)

            logits = model(images)
            loss = criterion(logits, masks)

            metrics = calculate_metrics(
                logits=logits,
                targets=masks,
                threshold=threshold,
            )

            total_loss += loss.item()
            total_dice_all += metrics["dice_all"]

            if metrics["dice_tumor"] is not None:
                total_dice_tumor += metrics["dice_tumor"]
                tumor_batches += 1

    avg_loss = total_loss / len(dataloader)
    avg_dice_all = total_dice_all / len(dataloader)
    avg_dice_tumor = total_dice_tumor / tumor_batches if tumor_batches > 0 else 0.0

    return avg_loss, avg_dice_all, avg_dice_tumor