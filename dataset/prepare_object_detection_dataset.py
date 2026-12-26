"""Build the local YOLO dangerous-object dataset without altering source data."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil


ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = ROOT / "dataset_frames"
OUTPUT_ROOT = Path(__file__).resolve().parent

# Only object types with source bounding-box annotations are included.
CLASS_INFO = {
    "knife": ("knife", "SHARP_DANGEROUS"),
    "sword": ("sword", "SHARP_DANGEROUS"),
    "handgun": ("handgun", "FIREARM_DANGEROUS"),
    "automatic_rifle": ("automatic rifle", "FIREARM_DANGEROUS"),
    "shotgun": ("shotgun", "FIREARM_DANGEROUS"),
    "smg": ("submachine gun", "FIREARM_DANGEROUS"),
    "sniper": ("sniper rifle", "FIREARM_DANGEROUS"),
}
CLASS_NAMES = list(CLASS_INFO)
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
SOURCE_CLASSES = {
    "Knife": "knife",
    "Sword": "sword",
    "Handgun": "handgun",
    "Automatic Rifle": "automatic_rifle",
    "Shotgun": "shotgun",
    "SMG": "smg",
    "Sniper": "sniper",
}


def collect_labeled_sources():
    by_digest = {}
    for source_name in ("weapon_detection", "sharp_object_detection"):
        source = SOURCE_ROOT / source_name
        for split in ("train", "val"):
            image_dir = source / split / "images"
            label_dir = source / split / "labels"
            for image in sorted(image_dir.iterdir()):
                if not image.is_file():
                    continue
                source_class = image.stem.rsplit("_", 1)[0]
                object_class = SOURCE_CLASSES.get(source_class)
                if object_class is None:
                    continue
                label_path = label_dir / f"{image.stem}.txt"
                if not label_path.is_file():
                    raise FileNotFoundError(label_path)
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                item = by_digest.setdefault(
                    digest,
                    {"image": image, "splits": set(), "objects": set()},
                )
                item["splits"].add(split)
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) != 5:
                        raise ValueError(f"Malformed annotation: {label_path}: {line}")
                    box = tuple(float(value) for value in fields[1:])
                    if any(value < 0 or value > 1 for value in box) or box[2] <= 0 or box[3] <= 0:
                        raise ValueError(f"Invalid normalized box: {label_path}: {line}")
                    item["objects"].add((object_class, *box))

    # Source validation images form the final test set. Reserve 1/7 of each
    # source training class as validation, by content hash for reproducibility.
    by_class = defaultdict(list)
    for digest, item in by_digest.items():
        by_class[sorted(item["objects"])[0][0]].append(digest)
    test_hashes = {digest for digest, item in by_digest.items() if "val" in item["splits"]}
    train_hashes, val_hashes = set(), set()
    for digests in by_class.values():
        eligible = sorted(digest for digest in digests if digest not in test_hashes)
        for index, digest in enumerate(eligible):
            (val_hashes if (index + 1) % 7 == 0 else train_hashes).add(digest)
    return by_digest, {"train": train_hashes, "val": val_hashes, "test": test_hashes}


def collect_negative_sequences():
    sequences = sorted(path for path in (SOURCE_ROOT / "Normal Class").iterdir() if path.is_dir())
    random.Random(20260929).shuffle(sequences)
    train_end = round(len(sequences) * 0.70)
    val_end = train_end + round(len(sequences) * 0.15)
    result = {"train": [], "val": [], "test": []}
    for index, sequence in enumerate(sequences):
        split = "train" if index < train_end else "val" if index < val_end else "test"
        result[split].append(sequence)
    return result


def link_or_copy(source: Path, destination: Path):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def build():
    labeled, labeled_splits = collect_labeled_sources()
    negative_sequences = collect_negative_sequences()
    planned = []
    for split, digests in labeled_splits.items():
        for digest in sorted(digests):
            item = labeled[digest]
            filename = f"{digest[:16]}{item['image'].suffix.lower()}"
            planned.append((split, filename, item["image"], sorted(item["objects"]), "annotated_weapon_source"))
    for split, sequences in negative_sequences.items():
        for sequence in sequences:
            for image in sorted(sequence.glob("*.jpg")):
                filename = f"cctv_{sequence.name}_{image.stem}{image.suffix.lower()}"
                planned.append((split, filename, image, [], "normal_cctv_negative"))

    ids = [f"{split}/{filename}" for split, filename, *_ in planned]
    if len(ids) != len(set(ids)):
        raise ValueError("Generated image IDs are not unique.")
    image_counts = Counter(split for split, *_ in planned)
    if any(not image_counts[split] for split in ("train", "val", "test")):
        raise ValueError(f"At least one output split is empty: {image_counts}")

    for split in ("train", "val", "test"):
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        # These are the dedicated generated YOLO trees; preserve the existing
        # dataset/train and dataset/test project folders at the output root.
        for base in (OUTPUT_ROOT / "images", OUTPUT_ROOT / "labels"):
            for old_file in (base / split).iterdir():
                if old_file.is_file():
                    old_file.unlink()

    annotations_path = OUTPUT_ROOT / "annotations.jsonl"
    class_counts = {split: Counter() for split in ("train", "val", "test")}
    source_counts = {split: Counter() for split in ("train", "val", "test")}
    with annotations_path.open("w", encoding="utf-8") as annotation_file:
        for split, filename, source, objects, source_type in planned:
            image_path = OUTPUT_ROOT / "images" / split / filename
            label_path = OUTPUT_ROOT / "labels" / split / f"{Path(filename).stem}.txt"
            link_or_copy(source, image_path)
            image_id = f"{split}/{filename}"
            yolo_lines = []
            for object_class, x_center, y_center, width, height in objects:
                class_id = CLASS_IDS[object_class]
                yolo_lines.append(
                    f"{class_id} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
                )
                class_counts[split][object_class] += 1
                annotation_file.write(json.dumps({
                    "object_name": CLASS_INFO[object_class][0],
                    "object_category": CLASS_INFO[object_class][1],
                    "bounding_box": {
                        "x_center": x_center,
                        "y_center": y_center,
                        "width": width,
                        "height": height,
                        "format": "yolo_xywh_normalized",
                    },
                    "image_id": image_id,
                    "yolo_class_id": class_id,
                }) + "\n")
            label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            source_counts[split][source_type] += 1

    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    (OUTPUT_ROOT / "data.yaml").write_text(
        f"path: '{OUTPUT_ROOT.resolve().as_posix()}'\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )
    summary = {
        "format": "YOLO object detection plus annotations.jsonl metadata",
        "image_counts": {split: image_counts[split] for split in ("train", "val", "test")},
        "source_types": {split: dict(source_counts[split]) for split in ("train", "val", "test")},
        "annotated_object_counts": {split: dict(class_counts[split]) for split in ("train", "val", "test")},
        "classes": [
            {"id": CLASS_IDS[name], "name": name, "object_name": CLASS_INFO[name][0], "object_category": CLASS_INFO[name][1]}
            for name in CLASS_NAMES
        ],
        "negative_images_use_empty_yolo_label_files": True,
        "normal_sequence_counts": {split: len(negative_sequences[split]) for split in ("train", "val", "test")},
        "images_hardlinked_when_supported": True,
    }
    (OUTPUT_ROOT / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT_ROOT / "DATASET_NOTES.md").write_text(
        "# Object detection dataset\n\n"
        "YOLO images and labels are under `images/{train,val,test}` and `labels/{train,val,test}`. "
        "Use `data.yaml` with Ultralytics. `annotations.jsonl` contains the requested `object_name`, "
        "`object_category`, normalized `bounding_box`, and `image_id` for each positive annotation.\n\n"
        "The local labeled sources support only knife, sword, handgun, automatic rifle, shotgun, "
        "submachine gun, and sniper rifle. Existing `Normal Class` CCTV sequences are included as "
        "negative examples with empty label files; entire sequences stay within one split.\n\n"
        "Coverage limitation: local data has no ground-truth boxes for ordinary objects such as phones, "
        "bottles, books, scissors, or most of the requested taxonomy (including broken glass and razor "
        "blades). Those classes are not assigned fabricated labels. This prepared local dataset does not "
        "yet cover the full requested taxonomy; add licensed, accurately annotated normal-object and "
        "additional dangerous-object sources before training a detector for all requested classes.\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
