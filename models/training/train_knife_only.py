"""Prepare and train a single-class knife detector from the converted dataset."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from ultralytics import YOLO


from backend.utils.paths import PROJECT_ROOT


ROOT = PROJECT_ROOT
SOURCE = ROOT / "dataset" / "guns_knives_coco"
DATASET = ROOT / "dataset" / "knife_only"
DATA_YAML = DATASET / "data.yaml"
RUNS = ROOT / "runs" / "detect"
RUN_NAME = "knife_only_detector"
INITIAL_MODEL = RUNS / "knife_dataset_training_20261001" / "weights" / "best.pt"


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare_dataset() -> dict:
    """Keep only knife boxes and preserve other frames as negative examples."""
    if not (SOURCE / "data.yaml").is_file():
        raise FileNotFoundError(f"Converted source dataset not found: {SOURCE}")

    summary = {"source": str(SOURCE), "classes": {"0": "knife"}, "splits": {}}
    for split, source_split in (("train", "train"), ("valid", "valid"), ("test", "test")):
        source_images = SOURCE / source_split / "images"
        source_labels = SOURCE / source_split / "labels"
        output_images = DATASET / split / "images"
        output_labels = DATASET / split / "labels"
        for directory in (output_images, output_labels):
            directory.mkdir(parents=True, exist_ok=True)
            for old_file in directory.iterdir():
                if old_file.is_file():
                    old_file.unlink()

        image_count = knife_boxes = negative_images = 0
        for image_path in sorted(source_images.iterdir()):
            if not image_path.is_file():
                continue
            label_path = source_labels / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(label_path)
            knife_lines = []
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Malformed annotation: {label_path}: {line}")
                if int(fields[0]) == 0:
                    knife_lines.append("0 " + " ".join(fields[1:]))

            destination_name = f"{image_path.stem}{image_path.suffix}"
            link_or_copy(image_path, output_images / destination_name)
            (output_labels / f"{Path(destination_name).stem}.txt").write_text(
                "\n".join(knife_lines) + ("\n" if knife_lines else ""), encoding="utf-8"
            )
            image_count += 1
            knife_boxes += len(knife_lines)
            negative_images += not bool(knife_lines)

        summary["splits"][split] = {
            "images": image_count,
            "knife_boxes": knife_boxes,
            "negative_images": negative_images,
        }

    DATA_YAML.write_text(
        f"path: '{DATASET.resolve().as_posix()}'\n"
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "names:\n  0: knife\n",
        encoding="utf-8",
    )
    (DATASET / "conversion_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train() -> dict:
    summary = prepare_dataset()
    checkpoint = INITIAL_MODEL if INITIAL_MODEL.is_file() else ROOT / "yolo11n.pt"
    model = YOLO(str(checkpoint))
    model.train(
        data=str(DATA_YAML),
        epochs=5,
        imgsz=256,
        batch=32,
        workers=0,
        device="cpu",
        patience=6,
        project=str(RUNS),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        pretrained=True,
        seed=42,
    )

    best_path = RUNS / RUN_NAME / "weights" / "best.pt"
    best_model = YOLO(str(best_path))
    metrics = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=320,
        batch=32,
        workers=0,
        device="cpu",
        project=str(RUNS),
        name=f"{RUN_NAME}_test",
        exist_ok=True,
        plots=True,
    )
    return {
        "dataset": summary,
        "checkpoint": str(best_path),
        "test": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        },
    }


def evaluate_best() -> dict:
    """Evaluate the saved best checkpoint without starting another train run."""
    best_path = RUNS / RUN_NAME / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {best_path}")
    metrics = YOLO(str(best_path)).val(
        data=str(DATA_YAML),
        split="test",
        imgsz=320,
        batch=32,
        workers=0,
        device="cpu",
        project=str(RUNS),
        name=f"{RUN_NAME}_test",
        exist_ok=True,
        plots=True,
    )
    return {
        "checkpoint": str(best_path),
        "test": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate_best() if args.evaluate else train(), indent=2))
