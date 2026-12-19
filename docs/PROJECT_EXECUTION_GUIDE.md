# Windows quick start

Use Python 3.12 x64. Extract all files, run setup.bat once and start.bat to launch. See [WINDOWS.md](../WINDOWS.md). The Linux instructions below are optional.

# Project Execution Guide

## First run

Use an x86-64 Linux system or Ubuntu 24.04 in Windows WSL2. On Windows run wsl --install -d Ubuntu-24.04 in an administrator terminal if needed, restart when prompted and complete the Ubuntu account setup. Inside Ubuntu run sudo apt update and sudo apt install -y python3.12 python3.12-venv git libgomp1. Extract the project and open its root in the Linux terminal. Avoid mixing Windows Python with Linux packages. Node 24 is needed only to rebuild the bundled UI. Install the Linux Node 24 distribution and check node -v and npm -v for frontend development.

```bash
bash setup.sh
bash start.sh
```

The setup creates .venv, installs Python dependencies, rebuilds the client when npm is present and runs tests. Open http://127.0.0.1:8000 and try Fixed time. The Windows batch files run directly on Windows. Use WINDOWS.md for native setup. Use Ctrl+C to stop. After setup the local grid needs no network.

## Verify and reproduce

In a second terminal at the same root run the following. Stop the server before replacing results or models.

```bash
source .venv/bin/activate
python --version
sumo --version
netgenerate --version
python -m src.city
python scripts/check_data.py
python -m pytest -q
python -m scripts.parity
python -m src.evaluate
python scripts/analyze.py
python -m scripts.plots
```

Expect SUMO 1.29, demo XML, reports/quality.json, 18 tests, three model comparisons, 90 result rows, paired intervals and three figures. The wheels supply SUMO tools on PATH. If a tool needs SUMO_HOME use export SUMO_HOME=$(python -c 'import sumo,os;print(os.path.dirname(sumo.__file__))'). For a standalone baseline run python -c "from src.evaluate import run; print(next(run())['metrics'])". See MODEL_TRAINING_GUIDE.md to retrain. With the server running, install Chromium using python -m playwright install chromium and run python tests/browser.py. Set CHROME to an existing Chromium binary if needed.
