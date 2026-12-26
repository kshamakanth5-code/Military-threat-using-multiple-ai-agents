# ATAS architecture and migration notes

## Runtime boundaries

- `backend/server.py` remains the FastAPI composition root and preserves the existing `backend.server:app` entry point.
- `backend/routes/` declares API route groups; handler implementations remain in the composition root because they currently share model state and helpers.
- `backend/api/schemas.py` contains request contracts.
- `backend/services/` contains reusable detection, risk, email, facial-expression, and threat-model services.
- `backend/agents/` contains the live activity/posture agents and alert/learning implementation.
- `backend/authentication/` contains password security helpers; `backend/database/` contains SQLite initialization.
- `frontend/src/pages/` and `command-center/src/pages/` contain the existing application screens. API URL construction lives in each frontend's `src/services/api.js`.
- The existing JavaScript agent mesh remains in the root `agents/` directory.
- `models/training/` contains training implementations; `models/` and `dataset/` provide organized catalogs. Large local assets stay in their existing, Git-ignored paths.

## Compatibility policy

The documented `backend.server:app` entry point, old `backend.*` service import paths, existing frontend entry points, and current data/checkpoint paths are retained. The API route paths and methods are registered by `backend/routes/`.

## Data and model handling

No dataset or model binary was copied, renamed, regenerated, or deleted. See `dataset/README.md` and `models/model_metadata/model_availability.json` for the current inventory and locations.

## Known missing functionality

No wear-classification code/data/weights or trained temporal activity GRU were found. The wear module is placeholders only; the activity pipeline uses its documented fallback when that GRU is absent.
