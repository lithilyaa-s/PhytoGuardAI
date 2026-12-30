"""Extract PlantVillage images from archive.zip and build stratified train/val/test splits."""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "archive.zip"
RAW_EXTRACT_DIR = PROJECT_ROOT / "data" / "raw" / "archive" / "PlantVillage"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_RATIOS = {"train": 0.75, "val": 0.15, "test": 0.10}
RANDOM_SEED = 42


def is_valid_image_bytes(data: bytes) -> bool:
    """Return True if raw bytes decode cleanly as an image header."""
    from io import BytesIO

    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        return True
    except Exception:
        return False


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset archive not found at {ZIP_PATH}")

    rng = random.Random(RANDOM_SEED)

    # Clear previous processed splits so reruns stay clean and reproducible
    for split in SPLIT_RATIOS:
        split_dir = PROCESSED_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    class_entries: dict[str, list[str]] = defaultdict(list)
    skipped_non_image: list[str] = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            parts = name.split("/")
            # Extract only top-level PlantVillage/<class>/<file> to avoid the duplicate plantvillage/PlantVillage copy
            if len(parts) != 3 or parts[0] != "PlantVillage":
                continue
            ext = Path(parts[2]).suffix.lower()
            if ext not in VALID_EXTENSIONS:
                skipped_non_image.append(name)
                continue
            class_entries[parts[1]].append(name)

        class_names = sorted(class_entries.keys())
        if not class_names:
            raise RuntimeError("No PlantVillage class folders found in archive.zip")

        split_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLIT_RATIOS}
        corrupt_files: list[str] = []

        print(f"Found {len(class_names)} classes. Extracting and splitting (75/15/10, seed={RANDOM_SEED})...")

        for cls in class_names:
            entries = sorted(class_entries[cls])
            rng.shuffle(entries)

            # First assign splits deterministically
            n = len(entries)
            n_train = int(n * SPLIT_RATIOS["train"])
            n_val = int(n * SPLIT_RATIOS["val"])
            assigned = [
                ("train", entries[:n_train]),
                ("val", entries[n_train : n_train + n_val]),
                ("test", entries[n_train + n_val :]),
            ]

            sample_saved = False
            for split, items in assigned:
                out_dir = PROCESSED_DIR / split / cls
                out_dir.mkdir(parents=True, exist_ok=True)
                for member in items:
                    raw_bytes = zf.read(member)
                    if not is_valid_image_bytes(raw_bytes):
                        corrupt_files.append(member)
                        continue
                    filename = Path(member).name
                    out_path = out_dir / filename
                    out_path.write_bytes(raw_bytes)
                    split_counts[split][cls] += 1

                    # Keep one representative test image per class for in-app demo testing
                    if split == "test" and not sample_saved:
                        sample_path = SAMPLES_DIR / f"{cls}{Path(filename).suffix.lower()}"
                        sample_path.write_bytes(raw_bytes)
                        sample_saved = True

            print(
                f"  {cls:48s} | train={split_counts['train'][cls]:4d} "
                f"val={split_counts['val'][cls]:3d} test={split_counts['test'][cls]:3d}"
            )

    # Save reproducible summary metadata
    summary = {
        "source": "PlantVillage (Kaggle: emmarex/plantdisease)",
        "random_seed": RANDOM_SEED,
        "split_ratios": SPLIT_RATIOS,
        "num_classes": len(class_names),
        "classes": class_names,
        "totals": {
            split: int(sum(split_counts[split].values())) for split in SPLIT_RATIOS
        },
        "per_class": {
            cls: {
                "train": int(split_counts["train"][cls]),
                "val": int(split_counts["val"][cls]),
                "test": int(split_counts["test"][cls]),
                "total": int(
                    split_counts["train"][cls]
                    + split_counts["val"][cls]
                    + split_counts["test"][cls]
                ),
            }
            for cls in class_names
        },
        "skipped_non_image_files": skipped_non_image,
        "corrupt_files": corrupt_files,
    }
    summary["totals"]["all"] = sum(summary["totals"].values())

    summary_path = PROCESSED_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nDone! Total valid images: {summary['totals']['all']}")
    print(f"Split totals: {summary['totals']}")
    print(f"Skipped non-image files: {len(skipped_non_image)}")
    print(f"Corrupt files skipped: {len(corrupt_files)}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
