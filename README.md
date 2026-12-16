<div align="center">

# 🌍 EcoTwin 🚦

### 🧠 Reinforcement Learning for Urban Carbon Dispersal

**🚗 Smart Traffic · 🌬️ Carbon Dispersion · 🤖 AI Signal Control · 📊 Live Analytics**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![React](https://img.shields.io/badge/React-19-149ECA?logo=react&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white) ![SUMO](https://img.shields.io/badge/SUMO-1.29-3A8D46) ![RL](https://img.shields.io/badge/RL-PPO%20%7C%20Double%20DQN-8A2BE2)

**✨ A digital twin for testing traffic control and environmental trade-offs ✨**

</div>

---

**Can traffic signals shorten stops while reducing CO₂ emissions and local carbon buildup?** EcoTwin tests this question in a simulated city. It compares six traffic controllers using the same vehicle demand and wind conditions, then shows how each decision affects traffic and estimated CO₂ concentration.

[Team](#development-team) · [Datasets](#datasets-and-data-sources) · [Architecture](#system-architecture) · [Technology stack](#technologies-and-tools) · [Windows setup](#run-on-windows) · [Results](#benchmark-results) · [Testing](#testing-and-reproduction)

![EcoTwin dashboard showing the SUMO road grid, live vehicles, signal directions, CO₂ heatmap and scenario controls](reports/browser_ppo.png)

*Recorded PPO simulation on a synthetic four-junction grid. The dashboard displays simulated vehicles and estimated CO₂ above background.*

## 🎯 Project mission

> **Can intelligent traffic signals reduce waiting time without increasing CO₂ emissions and local carbon buildup?**
>
> EcoTwin uses controlled simulation experiments to measure that trade-off—not assume the AI controller always wins.

## 👥 Development team

| Member | Name | Role | Responsibilities |
|---|---|---|---|
| 01 | **Pratha** | Data and Simulation Engineer | Generate traffic demand, validate routes, build the SUMO network, extract vehicle emissions and test the dispersion model. |
| 02 | **Hemachandra** | Reinforcement Learning Engineer | Define Gymnasium observations and actions, design the reward, train PPO and Double DQN, and verify saved policies. |
| 03 | **Vaishnavi** | Model Evaluation and Backend Engineer | Compare controllers across matched scenarios, maintain FastAPI and WebSockets, store run history and verify simulator consistency. |
| 04 | **Mani Chandra Sai Varala** | **Team Leader · Frontend and Integration Engineer** | Build the React and Leaflet dashboard, integrate the simulator and API, review pull requests, coordinate system tests and lead the final demonstration. |

## ✨ What EcoTwin does

- **Simulate traffic.** Set grid size, demand, truck share, wind, duration and a random seed. Close the west entry to explore a changed traffic pattern.
- **Compare signal strategies.** Run fixed-time, queue-actuated, pressure-based, PPO or Double DQN control. The benchmark also includes a traffic-only PPO variant.
- **Inspect a junction.** Select a signal to see queues by direction. Pause the run to examine the requested action and the latest reward components.
- **Track environmental effects.** View total emitted CO₂ in kilograms alongside a heatmap of estimated excess concentration in mg/m³.
- **Review experiments.** Explore training returns and benchmark results, export the benchmark CSV and download local run history as JSON.

## 🗂️ Datasets and data sources

**The current models learned from simulated driving episodes.** EcoTwin generates vehicles as the simulation runs. The agents observe queues, signal phases and estimated CO₂, choose a signal action and receive a reward. The demo CSV shows one traffic schedule. The training logs record learning progress, and the benchmark CSV records final comparisons.

| Data | Source and contents | Use in EcoTwin |
|---|---|---|
| [Road network](simulation/city.net.xml) | SUMO-generated 2 × 2 grid with four controlled junctions and 120 m links | Shared environment for training and evaluation |
| [Demo demand](reports/demand.csv) and [routes](simulation/demo/traffic.rou.xml) | Seed 1, 300 seconds, 264 scheduled vehicles across 8 routes, including 36 trucks and 228 cars | Inspect vehicle IDs, types, routes and departure seconds. [Quality checks](reports/quality.json) found zero duplicate IDs. |
| [Training scenarios](src/env.py) | Each episode samples 280–619 vehicles/hour/entry and an eastward wind component from −4 to +4 m/s. The generator uses a 10% truck probability. | Vary demand and wind over 250 episodes per policy, with 30 decisions per episode. |
| [Vehicle and dispersion model](src/city.py) | SUMO estimates CO₂ in mg/s using HBEFA3 passenger-car and heavy-vehicle classes. A 20 m grid models wind, diffusion and dilution. | Compute cumulative mass in kg and estimated excess concentration in mg/m³. No measured roadside CO₂ or weather feed was used. |
| [PPO](reports/ppo.json), [Double DQN](reports/dqn.json) and [traffic-only PPO](reports/traffic.json) | 750 episode summaries in total, including reward, mass, seed, learning rate and environmental weight | Review learning progress. These summaries do not contain full vehicle trajectories. |
| [Benchmark runs](reports/results.csv) and [summary](reports/summary.json) | 6 controllers × 3 scenarios × 5 held-out seeds = 90 runs | Compare emissions, waiting, travel time, throughput, queues and concentration across controllers. |

### 🌦️ Evaluation scenarios

Each controller runs for 300 seconds with the same five seeds, 92001–92005. Training draws traffic seeds below 90000. The peak scenario changes both demand and wind, so it cannot isolate the effect of traffic volume alone.

| Scenario | Vehicles/hour per entry | Wind along the east–west axis |
|---|---:|---|
| Normal | 400 | 2 m/s east |
| Calm | 400 | 0 m/s |
| Peak | 700 | 5 m/s west |

To regenerate the demo schedule after Windows setup, open Command Prompt in the repository root. These commands replace the demo XML and its validation reports.

```bat
call .venv\\Scripts\\activate.bat
python -m src.city
python scripts\\check_data.py
```

### 🌱 Recommended next dataset

**[Transport Victoria — Traffic Signal Volume Data](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data)** is a good first choice for calibrating EcoTwin’s traffic demand. Start with the [November 2026 release and data dictionary](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data/resource/147a0f24-1fe1-48fc-a5e4-aa5884e5db9f). The source is Victoria’s Department of Transport and Planning, Australia, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the provider and document transformations when sharing derived data.

The SCATS dataset records detector activations at signalized junctions in 15-minute intervals. It can capture morning peaks, evening peaks and differences between approaches that EcoTwin’s current constant demand setting misses. This source has **not** been imported or used for the reported results.

1. **Pratha** — Select sites with documented detector layouts. Check site and detector IDs, daily coverage, alarms and missing intervals. Reshape V00–V95 into time slots. Avoid counting the same traffic at multiple detectors. The source lists a maximum of 24 volume detectors per site.
2. **Hemachandra** — Extend the current single-demand generator to accept a schedule per entry. Use verified approach counts as a starting estimate of flow. For example, 100 vehicles in 15 minutes correspond to 400 vehicles/hour over that interval. A congested detector can measure constrained departures, so check queues before interpreting this as arrival demand.
3. **Vaishnavi** — Split by whole dates before training. For a November pilot, use days 1–20 for calibration and training, 21–25 for tuning and 26–30 for final testing. Compare simulated and observed detector counts using mean absolute error. Keep the final dates out of tuning.
4. **Mani Chandra Sai Varala** — Label each run by data source and date. Compare the original and recalibrated policies with fixed-time control under identical held-out conditions. Review total CO₂, CO₂ per completed trip, completed and unfinished trips, waiting and peak concentration together.

**📏 How to judge improvement.** Lower detector-count error means the simulation reproduces traffic counts more closely. To claim better signal control, show that the policy also improves traffic or emissions without suppressing trip completion. Traffic counts alone cannot validate atmospheric CO₂. That requires independent concentration measurements and local weather data. For a Hyderabad-specific study, prefer validated local junction counts and matching wind observations.

## 🏗️ System architecture

EcoTwin uses a **modular Python application with a React dashboard**. Training and live simulation share the same city and signal rules. Training runs through libsumo, while the dashboard uses TraCI to communicate with a separate SUMO process.

### 🧠 1. Training and policy export

```mermaid
flowchart TD
    Inputs["Road grid, traffic demand and wind"] --> City["SUMO via libsumo"]
    City --> State["Vehicle movement, queues and CO₂ rates"]
    State --> Grid["Wind and diffusion model"]
    Grid --> Env["Gymnasium observations and reward"]
    State --> Env
    Env --> Agent["Ray RLlib and PyTorch · PPO or Double DQN"]
    Agent -->|Signal request| City
    Agent -->|Export weights| Weights["NPZ policy files"]
```

The agent observes **26 values** and chooses from **16 joint signal requests** for four junctions. Every ten simulated seconds, it requests a direction for each junction. Signal timers enforce minimum green time, a three-second amber phase and a maximum hold.

The reward balances arrivals against waiting, queues, emission rate, peak CO₂ concentration, frequent switching and unequal queues. The traffic-only PPO experiment removes the two environmental penalties to test their effect.

### 🖥️ 2. Live simulation and dashboard

```mermaid
flowchart TD
    UI["React and Leaflet dashboard"] -->|REST controls| API["FastAPI"]
    API -->|Start or manage run| Runner["Simulation runner"]
    Runner --> City["SUMO via TraCI"]
    City -->|One-second updates| State["Traffic state and CO₂ grid"]
    State --> Controller["NumPy policy inference or conventional controller"]
    Weights["Saved NPZ weights"] --> Controller
    Controller -->|Requested phase| Timer["Signal timing rules"]
    Timer --> City
    State -->|Latest frame| API
    API -->|WebSocket updates| UI
    API -->|Run summaries| DB[("SQLite")]
    Reports["Benchmark and training files"] --> API
```

**🔗 Why this design works for the team**

- The same simulation rules support training, evaluation and live demonstrations. A parity test compares the two simulator interfaces.
- NumPy reads the saved weights for the supplied architectures. Teammates can run the desktop demo without installing the full training stack.
- REST handles commands such as start and pause. WebSockets deliver changing vehicle positions and grid values to the browser.
- One local worker owns one active simulation. Browser tabs share that session. Independent simultaneous users would need separate workers and session isolation.

[Detailed architecture diagrams](docs/SYSTEM_ARCHITECTURE.md) · [Design decisions](docs/ARCHITECTURE_DECISIONS.md) · [Mathematical foundations](docs/MATHEMATICAL_FOUNDATIONS.md)

## 🛠️ Technologies and tools

| Layer | Technologies | Purpose |
|---|---|---|
| Application | Python 3.12, NumPy | Simulation coordination, numerical calculations and saved-policy inference |
| Traffic simulation | Eclipse SUMO 1.29, TraCI, libsumo | Generate routes, advance vehicles, control simulated signals and collect emissions |
| Environmental model | NumPy, 2D advection–diffusion | Estimate how wind and mixing redistribute CO₂ across 20 m cells |
| Reinforcement learning | Gymnasium 1.0, Ray RLlib 2.48, PyTorch 2.7.1 | Define the environment and train PPO and Double DQN |
| Analysis | Pandas, SciPy, Matplotlib, TensorBoard | Compare matched runs, estimate uncertainty, plot results and track training |
| Backend | FastAPI, Pydantic, Uvicorn, WebSockets | Validate scenarios, serve endpoints and stream simulation frames |
| Frontend | React 19, TypeScript, Leaflet, Vite | Render the road grid, moving vehicles, concentration heatmap and charts |
| Storage | SQLite, NPZ, CSV, JSON | Store run summaries, network weights and evaluation data |
| Testing and collaboration | pytest, HTTPX, Playwright, Git, GitHub Actions | Test modules, API responses, browser behavior and repository changes |
| Packaging | Windows batch scripts, Docker Compose | Support local setup and an optional container workflow |

## 🪟 Run on Windows

Use **Windows 10 or 11 on an Intel or AMD 64-bit PC** with **Python 3.12 x64** and the Python launcher. The first setup needs internet access. The compiled dashboard, sample network and trained checkpoints are included.

Open **Command Prompt** in the folder containing `setup.bat`. Run these commands one at a time.

```bat
py -3.12 --version
setup.bat
run_role.bat
start.bat
```

1. **Setup** creates a local virtual environment, installs dependencies and runs the automated tests.
2. **Role check** runs the assigned workstream in each personal package. In the combined repository it runs all workstreams.
3. **Start** opens the dashboard in your browser. Keep the terminal open. Use the printed URL if port 8000 is busy. Press **Ctrl+C** to stop.

[Dashboard](http://127.0.0.1:8000) · [API documentation](http://127.0.0.1:8000/docs) · [Health check](http://127.0.0.1:8000/api/v1/health)

### 🏁 First comparison

Choose a **2 × 2 grid**, seed **92001**, demand **400 vehicles per hour per entry**, duration **100 seconds**, eastward wind **2 m/s** and northward wind **0 m/s**. Run fixed-time control first, then PPO and Double DQN without changing the scenario. Compare completed trips, waiting and emissions in History.

Learned policies use the 2 × 2 grid. Conventional controllers also support 3 × 3 and 4 × 4 grids. The recorded benchmarks below use longer runs than this quick demo.

## 📈 Benchmark results

The reference experiment includes **90 runs** across six controllers, three scenarios and five matched seeds. Each run lasts 300 simulated seconds. Each learned variant trained for 250 episodes.

### 🚦 Normal demand

| Controller | CO₂ emitted (kg) | Mean current stop (s) | Completed trips | Peak excess CO₂ (mg/m³) |
|---|---:|---:|---:|---:|
| Fixed time | **44.32** | 2.90 | **212.2** | **59.84** |
| Queue-actuated | 51.63 | 0.79 | 208.4 | 70.31 |
| Simplified max pressure | 49.59 | 0.96 | 210.6 | 68.73 |
| PPO | 51.38 | 3.21 | 192.4 | 62.75 |
| Double DQN | 49.97 | **0.76** | 209.2 | 66.98 |
| Traffic-only PPO | 48.97 | 1.03 | 208.2 | 69.98 |

**🔎 What we learned.** Double DQN shortened the average current stop by 2.14 seconds compared with fixed timing, while emitting 5.64 kg more CO₂ per run. Fixed timing had the lowest mean emissions in all three scenarios. The learned policies have yet to demonstrate a joint improvement in traffic and emissions.

The stop metric averages the current stopped duration of active vehicles over time. It can fall when vehicles move briefly between stops. Check trip completion and travel time before concluding that journeys became faster.

[Raw results](reports/results.csv) · [Paired comparisons](reports/paired.csv) · [Evaluation report](docs/MODEL_EVALUATION_REPORT.md)

## 🧪 Testing and reproduction

| Command | What it checks or produces |
|---|---|
| `test_all.bat` | Runs 18 automated tests, validates generated demand, compares saved policies and checks simulator parity. |
| `replay.bat` | Replays the 90 reference cases and checks emissions, wait, completed trips and peak concentration. |
| `browser_test.bat` | Installs Playwright and Chromium, starts an isolated server and tests dashboard interactions. |
| `rebuild_ui.bat` | Installs locked frontend dependencies, checks TypeScript and builds the dashboard. Requires Node.js 24. |
| `install_training.bat` | Installs the full training and analysis dependencies. |

**✅ Verification scope.** The 18 tests, browser exercise, frontend build and 90-case replay passed in the Linux verification environment. The Windows batch scripts and Docker deployment still need native verification.

### 🔁 Retrain the models

Use a separate working copy. These commands replace checkpoints, logs and evaluation outputs. Run the original replay check before training, and restart the backend after changing weights.

```bat
install_training.bat
call .venv\\Scripts\\activate.bat
python -m src.train ppo --episodes 250
python -m src.train dqn --episodes 250
python -m src.train traffic --weight 0 --episodes 250
python -m src.evaluate
python scripts\\analyze.py
python -m scripts.plots
```

## 🤝 Team development workflow

Create each feature branch from `develop`. Review changes through pull requests and merge the tested release into `main`.

| Owner | Branch | Primary files |
|---|---|---|
| Pratha | `feature/data-simulation` | `src/city.py`, `simulation/`, `scripts/check_data.py`, `tests/test_city.py` |
| Hemachandra | `feature/reinforcement-learning` | `src/env.py`, `src/train.py`, `src/predict.py`, `models/`, `tests/test_env.py` |
| Vaishnavi | `feature/evaluation-backend` | `src/evaluate.py`, `backend/`, `scripts/analyze.py`, `scripts/parity.py`, `tests/test_backend.py` |
| Mani Chandra Sai Varala | `feature/frontend-integration` | `frontend/`, `scripts/launch.py`, `scripts/browser_check.py`, `tests/browser.py`, `tests/test_integration.py`, launch scripts |

Commit only the files you changed. Include the scenario seed, test command and result in each pull request. Coordinate changes to shared observations, checkpoint formats and API fields with the teammate who consumes them. Keep virtual environments, local databases, credentials and `node_modules` out of Git.

## 🔭 Limitations and next experiments

EcoTwin uses synthetic routes, uniform wind and a simplified mixing layer. The concentration grid estimates excess CO₂ above background. It cannot establish health risk or predict street-level exposure in a real city.

The next experiment should integrate emissions over the entire ten-second decision interval, account for unfinished trips and repeat training with independent seeds. Larger grids could then test whether coordinated local agents scale better than the current centralized policy.

## 📚 Documentation

- [Windows setup and troubleshooting](WINDOWS.md)
- [Team execution guide](EcoTwin_Windows_Guide.pdf)
- [Model training guide](docs/MODEL_TRAINING_GUIDE.md)
- [Backend API](docs/BACKEND_API_DOCUMENTATION.md)
- [Test report](docs/TESTING_REPORT.md)
- [Project report](deliverables/EcoTwin_Report.pdf)
- [Review presentation](deliverables/EcoTwin_Review.pptx)

---

<div align="center">

### 🌿 EcoTwin — Simulate. Compare. Learn. Improve.

**Built for reproducible experiments in smarter, cleaner urban mobility.**

⭐ If this repository helps your research, consider starring it!

</div>
