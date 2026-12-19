# Troubleshooting Guide

|Symptom|Check and recovery|
|---|---|
|sumo missing|Activate .venv and check which sumo. Reinstall the pinned wheels inside Linux.|
|Blank page|Confirm frontend/dist/index.html. Run npm ci and npm run build inside frontend and restart the API.|
|422|Use a duration divisible by ten, a supported checkpoint and 2×2 for learned models.|
|409|Stop the current run or refresh to obtain the active session.|
|No first frame|Allow for Torch initialization and TraCI startup. Check terminal logs and /api/v1/state.|
|Old model output|Restart the server after changing weights. The runner caches policies.|
|Socket reconnect loop|Use the served page on port 8000 or the configured Vite proxy.|
|TestClient warning|The pinned stack passed. Retest a newer test transport separately before upgrading.|
|Empty chart|Start a run or regenerate reports. Never substitute synthetic metrics for a failed model.|
