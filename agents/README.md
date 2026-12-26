# Agent Modules

The frontend JavaScript agent mesh is split into one module per agent:

- `detectionAgent.js`
- `poseExtractionAgent.js`
- `activityRecognitionAgent.js`
- `intentPredictionAgent.js`
- `threatAnalysisAgent.js`
- `explainabilityAgent.js`
- `alertLearningAgent.js`
- `index.js` composes and exports the complete mesh.

The backend implementations are in `backend/agents/` and `backend/services/`. The backend exposes only the Python agent behavior present in the existing application; not every frontend agent definition has a separate Python module.
