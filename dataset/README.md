# ATAS datasets

The local dataset folders are currently Git-ignored and remain at their original paths to avoid moving or modifying large, locally managed data. This tracked directory provides the intended organization for future managed datasets.

| Purpose | Current source | Intended area |
|---|---|---|
| Normal and wall-crossing threat frames | `dataset_frames/Normal Class/`, `dataset_frames/Wall crossing/` | `dataset/normal_activity/` |
| Sharp-object detector data | `dataset_frames/sharp_object_detection/` | `dataset/object_detection/` |
| Weapon and dangerous-object detector data | `dataset_frames/weapon_detection/`, `dataset_frames/dangerous_object_detection/` | `dataset/weapon_detection/` |
| Newly extracted one-class knife dataset | `knife_dataset/` (`images/{train,val}`, `labels/{train,val}`) | `dataset/weapon_detection/` |
| Prepared YOLO datasets and annotations | `dataset/guns_knives_coco/`, `dataset/knife_only/`, `dataset/open_images_v7_objects/`, `dataset/images/`, `dataset/labels/` | `dataset/processed/`, `dataset/annotations/`, and task-specific folders |
| Human activity and motion data | `activity_dataset/` | `dataset/activity_recognition/` |
| Pose training inputs | Derived from labeled human-motion videos/frames | `dataset/pose_estimation/` |

Keep dataset families and labels separate. Preserve source license and attribution details, split manifests, and subject/sequence grouping when preparing data. See [DATASET_NOTES.md](./DATASET_NOTES.md), [README.json](./README.json), and [activity_dataset/README.md](../activity_dataset/README.md) for existing data notes and limitations.

The local `knife_dataset/` archive identifies its source as the University of Granada [OD-WeaponDetection](https://github.com/ari-dasci/OD-WeaponDetection), licensed CC BY-SA 4.0. It contains a single `knife` class with train/validation splits only. It remains at the extracted root path and is not wired into the existing training script, which expects a different dataset layout and test split.
