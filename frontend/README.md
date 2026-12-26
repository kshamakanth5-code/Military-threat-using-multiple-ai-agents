# ATAS primary frontend

The primary React/Vite dashboard is organized under `src/pages`, with reusable detection UI in `src/components`, heatmap helpers in `src/dashboard`, and backend URL configuration in `src/services/api.js`.

From the repository root:

```powershell
npm --prefix frontend install
npm --prefix frontend run dev
npm --prefix frontend run build
```

The app defaults to the FastAPI server at `http://localhost:8000`. Set `VITE_API_BASE_URL` in `frontend/.env.local` to override it.
