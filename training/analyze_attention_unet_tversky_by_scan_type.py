from pathlib import Path
import csv
from collections import defaultdict


ROOT_DIR = Path(__file__).resolve().parents[1]

METRICS_CSV = (
    ROOT_DIR
    / "outputs"
    / "segmentation_evaluation_attention_unet_tversky_thr07"
    / "metrics_per_image.csv"
)

OUTPUT_DIR = ROOT_DIR / "outputs" / "attention_unet_tversky_thr07_scan_type_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUTPUT_DIR / "scan_type_summary.csv"
SUMMARY_TXT = OUTPUT_DIR / "scan_type_summary.txt"


def parse_filename(filename):
    """
    Exemplu:
    brisc2025_test_00001_gl_ax_t1.jpg

    parts:
    ['brisc2025', 'test', '00001', 'gl', 'ax', 't1']
    """

    stem = Path(filename).stem.lower()
    parts = stem.split("_")

    tumor_code = "unknown"
    orientation = "unknown"
    sequence = "unknown"

    for part in parts:
        if part in ["gl", "me", "pi"]:
            tumor_code = part

        if part in ["ax", "sa", "co"]:
            orientation = part

        if part in ["t1", "t2", "flair"]:
            sequence = part

    tumor_map = {
        "gl": "glioma",
        "me": "meningioma",
        "pi": "pituitary",
    }

    orientation_map = {
        "ax": "axial",
        "sa": "sagittal",
        "co": "coronal",
    }

    tumor_type = tumor_map.get(tumor_code, "unknown")
    orientation_name = orientation_map.get(orientation, "unknown")

    scan_group = f"{tumor_code}_{orientation}_{sequence}"

    return tumor_type, orientation_name, sequence, scan_group


def average(values):
    if len(values) == 0:
        return 0.0

    return sum(values) / len(values)


def main():
    if not METRICS_CSV.exists():
        raise FileNotFoundError(f"Nu există fișierul: {METRICS_CSV}")

    groups = defaultdict(lambda: {
        "dice": [],
        "iou": [],
        "recall": [],
        "precision": [],
        "no_prediction": 0,
        "no_overlap": 0,
        "count": 0,
        "tumor_type": "",
        "orientation": "",
        "sequence": "",
    })

    with open(METRICS_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            filename = row["filename"]

            tumor_type, orientation, sequence, scan_group = parse_filename(filename)

            dice = float(row["dice"])
            iou = float(row["iou"])
            recall = float(row["recall"])
            precision = float(row["precision"])

            no_prediction = str(row["no_prediction"]).lower() == "true"
            no_overlap = str(row["no_overlap"]).lower() == "true"

            groups[scan_group]["dice"].append(dice)
            groups[scan_group]["iou"].append(iou)
            groups[scan_group]["recall"].append(recall)
            groups[scan_group]["precision"].append(precision)
            groups[scan_group]["count"] += 1
            groups[scan_group]["tumor_type"] = tumor_type
            groups[scan_group]["orientation"] = orientation
            groups[scan_group]["sequence"] = sequence

            if no_prediction:
                groups[scan_group]["no_prediction"] += 1

            if no_overlap:
                groups[scan_group]["no_overlap"] += 1

    rows = []

    for scan_group, stats in groups.items():
        rows.append({
            "scan_group": scan_group,
            "tumor_type": stats["tumor_type"],
            "orientation": stats["orientation"],
            "sequence": stats["sequence"],
            "count": stats["count"],
            "dice": average(stats["dice"]),
            "iou": average(stats["iou"]),
            "recall": average(stats["recall"]),
            "precision": average(stats["precision"]),
            "no_prediction": stats["no_prediction"],
            "no_overlap": stats["no_overlap"],
        })

    rows = sorted(rows, key=lambda x: x["dice"])

    print()
    print("Performanță pe tip de scanare, sortată după Dice:")
    print("-" * 120)

    for row in rows:
        print(
            f"{row['scan_group']:12s} | "
            f"{row['tumor_type']:10s} | "
            f"{row['orientation']:9s} | "
            f"{row['sequence']:6s} | "
            f"count={row['count']:3d} | "
            f"Dice={row['dice']:.4f} | "
            f"IoU={row['iou']:.4f} | "
            f"Recall={row['recall'] * 100:.2f}% | "
            f"Precision={row['precision'] * 100:.2f}% | "
            f"fără predicție={row['no_prediction']} | "
            f"fără suprapunere={row['no_overlap']}"
        )

    with open(SUMMARY_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scan_group",
                "tumor_type",
                "orientation",
                "sequence",
                "count",
                "dice",
                "iou",
                "recall",
                "precision",
                "no_prediction",
                "no_overlap",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    with open(SUMMARY_TXT, mode="w", encoding="utf-8") as f:
        f.write("Analiza Attention U-Net + BCE Tversky, threshold 0.7, pe tipuri de scanare\n")
        f.write("=" * 60 + "\n\n")

        for row in rows:
            f.write(
                f"{row['scan_group']:12s} | "
                f"{row['tumor_type']:10s} | "
                f"{row['orientation']:9s} | "
                f"{row['sequence']:6s} | "
                f"count={row['count']:3d} | "
                f"Dice={row['dice']:.4f} | "
                f"IoU={row['iou']:.4f} | "
                f"Recall={row['recall'] * 100:.2f}% | "
                f"Precision={row['precision'] * 100:.2f}% | "
                f"fără predicție={row['no_prediction']} | "
                f"fără suprapunere={row['no_overlap']}\n"
            )

    print()
    print(f"CSV salvat în: {SUMMARY_CSV}")
    print(f"Rezumat salvat în: {SUMMARY_TXT}")


if __name__ == "__main__":
    main()