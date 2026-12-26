# Model inventory

Model binaries remain at their existing paths to preserve runtime and training compatibility. This directory is the organized catalog for future model releases. The availability manifest records the current files and the missing temporal activity checkpoint.

| Model type | Current location | Availability |
|---|---|---|
| YOLO person/object detector | `yolo11n.pt` | Present |
| YOLO pose estimator | `yolo11n-pose.pt` | Present |
| YOLO classifier base | `yolo11n-cls.pt` | Present |
| YOLO-World detector | `yolov8s-worldv2.pt` | Present |
| Threat image classifier | `backend/threat_model.pth` | Present |
| Human-motion image classifier | `backend/atas_human_motion_image_model.pth` | Present |
| CMU binary activity image model | `backend/cmu_binary_activity_model.pth` | Present |
| HAR image model | `backend/har_starter_image_model.pth` | Present |
| Temporal activity GRU | `models/activity_recognition/activity_model.pth` | Not present |
| Fine-tuned YOLO checkpoints | `runs/detect/*/weights/best.pt` | Multiple local checkpoints present |

The FastAPI backend currently selects detector checkpoints from `runs/` and root-level pretrained files. See [model_availability.json](./model_metadata/model_availability.json) and the root README for setup details.
