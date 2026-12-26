# ATAS — AI Threat Anticipation System

ATAS is a computer-vision decision-support prototype. The browser dashboard submits camera frames to a FastAPI backend, which combines person/object detection, pose and activity cues, temporal context, and risk analysis. Confirmed high-confidence events can enter an authenticated alert workflow.

Scores and labels are probabilistic signals for human review, not proof of intent or criminal activity.

## What is in this repository

- Two React/Vite user interfaces: `frontend/` (primary dashboard) and `command-center/` (alternate interface).
- A FastAPI service with camera analysis, account and password-reset endpoints, risk reports, model prediction/training, feedback, and alert processing.
- JavaScript agent definitions in the root `agents/` folder; Python agent/runtime implementations in `backend/agents/`.
- Python services for object detection, risk aggregation, temporal context, facial-expression helpers, email, and the threat image model.
- Model training implementations under `models/training/`, with compatibility imports and commands retained under `backend/`.
- Existing datasets and checkpoints cataloged under `dataset/` and `models/`. Large local assets have **not** been moved or duplicated.
- Placeholder-only `wear_classification/`; no wear-classification code, dataset, or weights were found.

## Architecture

```text
Browser camera
    |
    v
React dashboard (frontend/ or command-center/)
    |
    v
FastAPI composition root: backend/server.py
    |-- backend/routes/             API route groups
    |-- backend/api/schemas.py      Request contracts
    |-- backend/authentication/     Password helpers
    |-- backend/database/           SQLite initialization
    |-- backend/agents/             Activity, posture, alert/learning
    |-- backend/services/           Detection, threat, risk, email services
    |-- backend/utils/paths.py      Stable project/data roots
    |
    +--> local SQLite: backend/accounts.db
    +--> optional Supabase threat-alert queue
    +--> SMTP delivery for eligible alerts
```

The route tables are separated into `backend/routes/`; their handlers remain in `backend/server.py` because the current endpoints share model state and helper functions. This keeps the existing `backend.server:app` entry point and tested handler import paths working while establishing route boundaries.

## Folder map

```text
.
|-- agents/                         Existing JavaScript agent mesh
|-- backend/
|   |-- api/schemas.py              Request models
|   |-- routes/                     Auth, analysis, alerts, system routes
|   |-- services/                   Detection, risk, mail, threat model
|   |-- agents/                     Activity, posture, alert/learning logic
|   |-- authentication/             Password digest helper
|   |-- database/                   SQLite account schema initialization
|   |-- utils/paths.py              Repository and asset path constants
|   |-- server.py                   FastAPI app and endpoint handlers
|   `-- *.py                        Compatibility imports for old module paths
|-- frontend/
|   `-- src/
|       |-- pages/                  Primary dashboard page
|       |-- components/             Reusable detection label
|       |-- dashboard/              Risk visualization helpers
|       |-- services/               Configurable API URL
|       `-- hooks/                  Reserved for shared React hooks
|-- command-center/
|   `-- src/pages/                  Alternate command-center page
|-- dataset/
|   |-- raw/, processed/, annotations/
|   `-- object_detection/, pose_estimation/, activity_recognition/,
|       weapon_detection/, normal_activity/
|-- activity_dataset/               Existing activity/motion sources (local)
|-- dataset_frames/                 Existing threat/object frames (local)
|-- knife_dataset/                  Extracted one-class knife data (local, ignored)
|-- models/
|   |-- object_detection/, pose_estimation/, activity_recognition/,
|   |-- threat_classification/, evaluation/, model_metadata/
|   `-- training/                   Training implementation
|-- wear_classification/            Empty-feature documentation/placeholders
|-- database/                       SQLite/Supabase documentation catalog
|-- supabase/                       Supabase CLI config, migrations, functions
|-- documentation/                  Architecture notes
|-- config/                         Configuration guidance
|-- scripts/                        Dataset organization utility
|-- tests/                          Python unittest suite
|-- requirements.txt
|-- .env.example
`-- README.md
```

The old import paths (`backend.object_detection`, `backend.activity_recognition`, `backend.train_activity`, etc.) remain as compatibility shims. Use the new package paths for new code.

## Technology

- **Backend:** Python, FastAPI, Uvicorn, Pydantic, SQLite
- **Vision/ML:** PyTorch, Torchvision, Ultralytics YOLO, OpenCV, Pillow, Transformers/CLIP dependencies
- **Frontend:** React 19, Vite, Framer Motion, Lucide React
- **Optional integrations:** Supabase REST/PostgreSQL for queued alerts; SMTP for email

## Setup

### Python backend

From the repository root in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Copy `.env.example` to `.env` and set only the server-side values required for the features you enable. For email, configure `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM`, `SMTP_USERNAME`, `SMTP_PASSWORD`, and `ALERT_EMAIL`. For Supabase queueing, configure `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY`. Use a Gmail App Password, not your normal account password.

Start the API:

```powershell
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000
```

Check `http://localhost:8000/api/health`; interactive API documentation is at `http://localhost:8000/docs`.

### Primary frontend

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://localhost:4173`. The frontend defaults to the API at `http://localhost:8000`; override it in `frontend/.env.local`:

```env
VITE_API_BASE_URL=http://localhost:8000
```

### Alternate command center

```powershell
npm --prefix command-center install
npm --prefix command-center run dev
```

Both Vite apps default to port `4173`; run one at a time unless you change the selected app's Vite port. The alternate app also supports `VITE_API_BASE_URL` in `command-center/.env.local`.

## Data and model assets

Existing data and model binaries were left in place to preserve the local setup. `dataset/README.md` maps current data roots to the intended task folders. Training scripts and the inference service still reference the original locations.

### Models observed in the workspace

| Asset | Local path | Status |
|---|---|---|
| YOLO person/object detector | `yolo11n.pt` | Present |
| YOLO pose estimator | `yolo11n-pose.pt` | Present |
| YOLO classifier base | `yolo11n-cls.pt` | Present |
| YOLO-World detector | `yolov8s-worldv2.pt` | Present |
| Threat image classifier | `backend/threat_model.pth` | Present |
| ATAS human-motion image classifier | `backend/atas_human_motion_image_model.pth` | Present |
| CMU binary activity image model | `backend/cmu_binary_activity_model.pth` | Present |
| HAR image model | `backend/har_starter_image_model.pth` | Present |
| Temporal activity GRU | `models/activity_recognition/activity_model.pth` | **Missing** |
| Fine-tuned YOLO detectors | `runs/detect/*/weights/best.pt` | Multiple local checkpoints present |
| Sharp/non-sharp classifier | `runs/classify/sharp_vs_nonsharp_classifier/weights/best.pt` | Present |

See [models/model_metadata/model_availability.json](./models/model_metadata/model_availability.json). The backend currently resolves base weights at the repository root and fine-tuned detector candidates under `runs/`.

### Dataset limitations

- The threat image classifier uses the `Normal Class` and `Wall crossing` labels.
- Object datasets do not cover every requested class; see [dataset/DATASET_NOTES.md](./dataset/DATASET_NOTES.md) and [dataset/README.md](./dataset/README.md).
- Activity training requires genuine subject-separated labeled clips. See [activity_dataset/README.md](./activity_dataset/README.md).
- Do not infer activity labels from weapon, scene, or wall-crossing labels.

## Main capabilities

### Detection and pose

The backend uses available YOLO weights for person, pose, and object cues. Sharp-object candidates are temporally confirmed and reported as a generic sharp-object category. Overlap suppression and confidence thresholds reduce duplicate/ambiguous reports but cannot eliminate false positives or false negatives. A model detection is not proof an item is dangerous.

### Activity and context

The activity recognizer retains short pose histories and can load a temporal GRU. That GRU checkpoint is absent, so the live path falls back to coarse posture and movement signals. Temporal and anomaly reports provide supporting context, not a definitive event classification.

### Heatmaps and risk

The dashboard overlays per-person and per-object risk regions using frame-relative percentage coordinates. Default heatmap threshold is `RISK_THRESHOLD_HEATMAP=60`; risk bands range from normal/low through high, serious, very high, and critical. Risk values require calibration against representative labeled data.

### Authentication and email alerts

Operator accounts and sessions use local SQLite. Passwords are PBKDF2-SHA256 digests with unique salts. Protected requests use:

```text
Authorization: Bearer <sessionToken>
```

Eligible alerts use a normalized confidence threshold of `0.75` and a per-user cooldown (`ALERT_COOLDOWN_MINUTES`, default 5). The backend inserts a pending Supabase row, claims it for processing, sends via SMTP, then records `sent` or `failed`. Keep service-role credentials and SMTP secrets server-side. Do not enable a Resend database webhook while SMTP queue delivery is active.

## API endpoints

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | Backend/model/email status |
| POST | `/api/register` | Create operator account |
| POST | `/api/login` | Authenticate and create session |
| POST | `/api/forgot-password` | Request a reset link |
| POST | `/api/reset-password` | Consume a one-time reset token |
| POST | `/api/resend-confirmation` | Resend account confirmation |
| POST | `/api/analyze-frame` | Analyze a camera frame |
| POST | `/api/threat-alert` | Process an authenticated threat event |
| POST | `/api/test-threat-email` | Exercise alert/SMTP delivery |
| GET | `/api/agents` | Return agent-mesh state |
| POST | `/api/agent-feedback` | Record operator feedback |
| GET | `/api/dataset` | Return dataset/model overview |
| POST | `/api/multimodal-risk` | Build multimodal risk report |
| POST | `/api/temporal-context` | Build temporal context |
| POST | `/api/anomaly-risk` | Build anomaly report |
| GET | `/api/research-mode` | Return research metadata |
| POST | `/api/train` | Train the two-class threat image model |
| POST | `/api/predict` | Predict from an image path |

## Training and maintenance commands

Training implementations are in `models/training/`. Existing backend module paths remain supported:

```powershell
python -m models.training.train_activity
python -m models.training.train_weapon
python -m models.training.train_knife_only
python -m models.training.train_guns_knives_coco
python -m models.training.train_har_starter
python -m models.training.train_atas_human_motion
python -m models.training.train_cmu_binary_activity
python -m models.training.train_open_images_v7_objects
python -m models.training.train_sharp_binary_classifier
python -m scripts.organize_datasets
```

Several training scripts require locally prepared datasets, optional downloads/packages, or source paths that must exist. Review each script and the dataset notes before running; training was not executed as part of this reorganization.

## Testing

Use the activated project virtual environment:

```powershell
python -m unittest discover -s tests -v
npm --prefix frontend run build
npm --prefix command-center run build
```

The Python suite covers activity classification, object confirmation, risk/context helpers, password reset, and alert policy/cooldown behavior. Optional legacy Edge Function tests:

```powershell
deno test -A supabase/functions/send-threat-alert/index_test.ts
```

## Wear classification

`wear_classification/` is independent and contains documentation placeholders only. No wear/clothing classifier, labeled training dataset, preprocessing pipeline, or weights were present during the inventory. No synthetic data or fake model was added.

## Known limitations and responsible use

- Camera analysis is periodic rather than full-frame-rate; this limits gait distinctions.
- Existing activity data does not establish reliable real-world performance for every configured label.
- Detector performance depends on camera view, lighting, distance, occlusion, and training coverage.
- Physical-aggression heuristics are not proof a fight occurred.
- Threat and heatmap scores are not calibrated for all deployment conditions.
- Browser notifications do not provide background mobile push.
- Operators should review source imagery and evidence before acting.
- Do not use ATAS as the sole basis for law-enforcement, employment, housing, education, or other high-impact decisions.
