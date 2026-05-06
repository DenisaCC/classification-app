from pathlib import Path

DATASET_PATH = Path("../data/raw")


def print_folder_structure(path: Path, max_depth: int = 3, current_depth: int = 0):
    if current_depth > max_depth:
        return

    if not path.exists():
        print(f"[ERROR] Folderul nu exista: {path}")
        return

    indent = "    " * current_depth
    print(f"{indent}- {path.name}")

    if path.is_dir():
        for item in sorted(path.iterdir()):
            print_folder_structure(item, max_depth, current_depth + 1)


if __name__ == "__main__":
    print("Verific structura datasetului...\n")
    print_folder_structure(DATASET_PATH)