# ATAS alternate command center

This is the alternate React/Vite interface. The existing screen lives in `src/pages/CommandCenterPage.jsx`; API URL configuration is in `src/services/api.js`. Its agent data is kept local in `src/agents.js`.

From the repository root:

```powershell
npm --prefix command-center install
npm --prefix command-center run dev
npm --prefix command-center run build
```

The app defaults to the FastAPI server at `http://localhost:8000`. Set `VITE_API_BASE_URL` in `command-center/.env.local` to override it. The primary frontend also defaults to port `4173`; run only one on that port at a time.
