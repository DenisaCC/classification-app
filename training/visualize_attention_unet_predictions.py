from pathlib import Path
import csv
import random

import numpy as np
from PIL import Image, ImageDraw

import torch
import torchvision.transforms.functional as TF

from src.attention_unet import AttentionUNet


# =========================
# CONFIG
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

TEST_IMAGES_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "images"
TEST_MASKS_DIR = ROOT_DIR / "data" / "brisc2025" / "segmentation_task" / "test" / "masks"

# Modelul final ales
# Modelul final ales
MODEL_PATH = ROOT_DIR / "checkpoints" / "attention_unet_tversky_hardweighted_best.pth"

# CSV-ul rezultat din evaluarea finala la threshold 0.7
METRICS_CSV = (
    ROOT_DIR
    / "outputs"
    / "segmentation_evaluation_attention_unet_tversky_hardweighted_thr07"
    / "metrics_per_image.csv"
)

OUTPUT_DIR = ROOT_DIR / "outputs" / "attention_unet_tversky_hardweighted_thr07_visual_predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
THRESHOLD = 0.7

WORST_N = 20
BEST_N = 10
GLIOMA_WORST_N = 20
RANDOM_N = 15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


# =========================
# UTILS
# =========================

def get_tumor_type_from_name(filename):
    stem = Path(filename).stem.lower()
    parts = stem.split("_")

    if "gl" in parts:
        return "glioma"

    if "me" in parts:
        return "meningioma"

    if "pi" in parts:
        return "pituitary"

    return "unknown"


def read_metrics_csv(csv_path):
    rows = []

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            row["dice"] = float(row["dice"])
            row["iou"] = float(row["iou"])
            row["recall"] = float(row["recall"])
            row["precision"] = float(row["precision"])

            row["no_prediction"] = str(row["no_prediction"]).strip().lower() == "true"
            row["no_overlap"] = str(row["no_overlap"]).strip().lower() == "true"

            rows.append(row)

    return rows


def build_file_maps(images_dir, masks_dir):
    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(list(Path(images_dir).glob(ext)))

    mask_paths = []
    for ext in ["*.png", "*.jpg", "*.jpeg"]:
        mask_paths.extend(list(Path(masks_dir).glob(ext)))

    images_by_name = {p.name: p for p in image_paths}
    masks_by_stem = {p.stem: p for p in mask_paths}

    return images_by_name, masks_by_stem


def load_image_and_mask(image_path, mask_path):
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    image = TF.resize(
        image,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        interpolation=TF.InterpolationMode.BILINEAR,
    )

    mask = TF.resize(
        mask,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        interpolation=TF.InterpolationMode.NEAREST,
    )

    mask_tensor = TF.to_tensor(mask)
    mask_tensor = (mask_tensor > 0.5).float()

    return image, mask_tensor


def predict_mask(model, image):
    image_tensor = TF.to_tensor(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.sigmoid(logits)

    prob_map = probs.squeeze(0).squeeze(0).cpu().numpy()
    pred_mask = (prob_map >= THRESHOLD).astype(np.float32)

    return prob_map, pred_mask


def mask_to_rgb(mask):
    mask = (mask > 0.5).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").convert("RGB")

    return mask_img

def probability_to_rgb(prob_map):
    """
    Hartă de probabilitate:
    - negru = probabilitate mică
    - alb = probabilitate mare
    """

    prob_map = np.clip(prob_map, 0.0, 1.0)
    prob_img = (prob_map * 255).astype(np.uint8)

    return Image.fromarray(prob_img, mode="L").convert("RGB")

def overlay_single_mask(image, mask, color, alpha=0.45):
    image_np = np.array(image).astype(np.float32)
    mask_bool = mask > 0.5

    overlay = image_np.copy()
    color_np = np.array(color).astype(np.float32)

    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool]
        + alpha * color_np
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay)


def overlay_comparison(image, gt_mask, pred_mask, alpha=0.55):
    """
    Legenda:
    verde  = zona din masca reala ratata de model
    rosu   = zona prezisa in plus
    galben = suprapunere corecta intre predictie si masca reala
    """

    image_np = np.array(image).astype(np.float32)

    gt = gt_mask > 0.5
    pred = pred_mask > 0.5

    gt_only = gt & (~pred)
    pred_only = pred & (~gt)
    overlap = gt & pred

    result = image_np.copy()

    green = np.array([0, 255, 0]).astype(np.float32)
    red = np.array([255, 0, 0]).astype(np.float32)
    yellow = np.array([255, 255, 0]).astype(np.float32)

    result[gt_only] = (1 - alpha) * result[gt_only] + alpha * green
    result[pred_only] = (1 - alpha) * result[pred_only] + alpha * red
    result[overlap] = (1 - alpha) * result[overlap] + alpha * yellow

    result = np.clip(result, 0, 255).astype(np.uint8)

    return Image.fromarray(result)


def add_panel_title(image, title):
    title_height = 26

    canvas = Image.new(
        "RGB",
        (image.width, image.height + title_height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill="black")

    canvas.paste(image, (0, title_height))

    return canvas


def create_visual_sheet(
    image,
    gt_mask,
    prob_map,
    pred_mask,
    filename,
    tumor_type,
    dice,
    iou,
    recall,
    precision,
):
    gt_mask_np = gt_mask.squeeze(0).numpy()
    pred_mask_np = pred_mask

    gt_mask_img = mask_to_rgb(gt_mask_np)
    prob_map_img = probability_to_rgb(prob_map)
    pred_mask_img = mask_to_rgb(pred_mask_np)

    comparison_overlay = overlay_comparison(
        image=image,
        gt_mask=gt_mask_np,
        pred_mask=pred_mask_np,
    )

    gt_pixels = prob_map[gt_mask_np > 0.5]

    if gt_pixels.size > 0:
        mean_prob_in_gt = float(gt_pixels.mean())
        max_prob_in_gt = float(gt_pixels.max())
    else:
        mean_prob_in_gt = 0.0
        max_prob_in_gt = 0.0

    max_prob_global = float(prob_map.max())

    panels = [
        add_panel_title(image, "Imagine originala"),
        add_panel_title(gt_mask_img, "Masca reala"),
        add_panel_title(prob_map_img, "Probability map"),
        add_panel_title(pred_mask_img, "Predictie binara"),
        add_panel_title(comparison_overlay, "Comparatie"),
    ]

    panel_width = panels[0].width
    panel_height = panels[0].height

    header_height = 74
    sheet_width = panel_width * len(panels)
    sheet_height = header_height + panel_height

    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)

    header = (
        f"{filename} | {tumor_type} | "
        f"Dice={dice:.4f} | IoU={iou:.4f} | "
        f"Recall={recall * 100:.2f}% | Precision={precision * 100:.2f}%"
    )

    prob_info = (
        f"Prob in masca reala: mean={mean_prob_in_gt:.3f}, "
        f"max={max_prob_in_gt:.3f} | "
        f"Prob maxima globala={max_prob_global:.3f} | "
        f"Threshold={THRESHOLD}"
    )

    legend = (
        "Legenda comparatie: verde = zona reala ratata, "
        "rosu = predictie in plus, galben = suprapunere corecta"
    )

    draw.text((8, 8), header, fill="black")
    draw.text((8, 30), prob_info, fill="black")
    draw.text((8, 52), legend, fill="black")

    x = 0
    for panel in panels:
        sheet.paste(panel, (x, header_height))
        x += panel_width

    return sheet


def safe_filename(name):
    return (
        name.replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def save_selected_cases(model, rows, category_name, images_by_name, masks_by_stem):
    category_dir = OUTPUT_DIR / category_name
    category_dir.mkdir(parents=True, exist_ok=True)

    print()
    print(f"Salvez categoria: {category_name}")
    print(f"Numar cazuri: {len(rows)}")

    for idx, row in enumerate(rows, start=1):
        filename = row["filename"]

        image_path = images_by_name.get(filename)
        if image_path is None:
            print(f"Imagine negasita: {filename}")
            continue

        mask_path = masks_by_stem.get(Path(filename).stem)
        if mask_path is None:
            print(f"Masca negasita pentru: {filename}")
            continue

        image, gt_mask = load_image_and_mask(image_path, mask_path)
        prob_map, pred_mask = predict_mask(model, image)

        visual_sheet = create_visual_sheet(
            image=image,
            gt_mask=gt_mask,
            prob_map=prob_map,
            pred_mask=pred_mask,
            filename=filename,
            tumor_type=row["tumor_type"],
            dice=row["dice"],
            iou=row["iou"],
            recall=row["recall"],
            precision=row["precision"],
        )

        output_name = (
            f"{idx:03d}_dice_{row['dice']:.4f}_"
            f"iou_{row['iou']:.4f}_"
            f"{safe_filename(Path(filename).stem)}.png"
        )

        output_path = category_dir / output_name
        visual_sheet.save(output_path)

    print(f"Salvat in: {category_dir}")


# =========================
# MAIN
# =========================

def main():
    random.seed(SEED)

    print(f"Device folosit: {DEVICE}")
    print(f"Model folosit: {MODEL_PATH}")
    print(f"Threshold folosit: {THRESHOLD}")
    print(f"CSV metrici: {METRICS_CSV}")

    if not METRICS_CSV.exists():
        raise FileNotFoundError(
            f"Nu exista CSV-ul cu metrici: {METRICS_CSV}. "
            f"Ruleaza mai intai evaluarea finala pentru modelul weighted la threshold 0.8."
        )

    rows = read_metrics_csv(METRICS_CSV)

    print(f"Total imagini in CSV: {len(rows)}")

    images_by_name, masks_by_stem = build_file_maps(
        images_dir=TEST_IMAGES_DIR,
        masks_dir=TEST_MASKS_DIR,
    )

    model = AttentionUNet(
        in_channels=3,
        out_channels=1,
        base_channels=32,
    ).to(DEVICE)

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    # =========================
    # SELECTARE CAZURI
    # =========================

    rows_sorted_by_dice = sorted(rows, key=lambda x: x["dice"])

    worst_cases = rows_sorted_by_dice[:WORST_N]
    best_cases = list(reversed(rows_sorted_by_dice[-BEST_N:]))

    no_overlap_cases = [
        row for row in rows
        if row["no_overlap"]
    ]

    no_prediction_cases = [
        row for row in rows
        if row["no_prediction"]
    ]

    glioma_cases = [
        row for row in rows
        if row["tumor_type"] == "glioma"
    ]

    glioma_worst_cases = sorted(
        glioma_cases,
        key=lambda x: x["dice"],
    )[:GLIOMA_WORST_N]

    random_cases = random.sample(
        rows,
        k=min(RANDOM_N, len(rows)),
    )

    # =========================
    # SALVARE VIZUALIZARI
    # =========================

    save_selected_cases(
        model=model,
        rows=worst_cases,
        category_name="worst_overall",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    save_selected_cases(
        model=model,
        rows=glioma_worst_cases,
        category_name="worst_glioma",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    save_selected_cases(
        model=model,
        rows=no_overlap_cases,
        category_name="no_overlap",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    save_selected_cases(
        model=model,
        rows=no_prediction_cases,
        category_name="no_prediction",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    save_selected_cases(
        model=model,
        rows=best_cases,
        category_name="best_overall",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    save_selected_cases(
        model=model,
        rows=random_cases,
        category_name="random_examples",
        images_by_name=images_by_name,
        masks_by_stem=masks_by_stem,
    )

    print()
    print("Vizualizari finalizate.")
    print(f"Rezultate salvate in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()