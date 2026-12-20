# Windows quick start

Use Python 3.12 x64. Extract all files, run setup.bat once and start.bat to launch. See [WINDOWS.md](../WINDOWS.md). The Linux instructions below are optional.

# Requirements

The review requires a SUMO grid, simultaneous vehicle and emissions streaming, a Gym-compatible agent, live controls, a heatmap, evaluation, documentation and a demonstration. Use the 2×2 case for all learned comparisons. Keep the UI, API and policy on the same release.

The reference run used Linux x86-64, CPython 3.12, CPU Torch and Node 24. Budget 4 CPU cores, 8 GB RAM and 6 GB free disk for sequential development as a planning estimate. No GPU, cloud key, map tiles or downloaded traffic data are needed. Dependency installation needs internet. See requirements.txt, reports/linux-lock.txt and frontend/package-lock.json.
