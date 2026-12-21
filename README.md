<div align="center">

# 🌍 EcoTwin 🚦

### 🧠 Reinforcement Learning for Urban Carbon Dispersal

**🚗 Smart Traffic · 🌬️ Carbon Dispersion · 🤖 AI Signal Control · 📊 Live Analytics**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![React](https://img.shields.io/badge/React-19-149ECA?logo=react&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white) ![SUMO](https://img.shields.io/badge/SUMO-1.29-3A8D46) ![RL](https://img.shields.io/badge/RL-PPO%20%7C%20DQN%20%7C%20Shared%20PPO-8A2BE2)

**✨ A digital twin for testing traffic control and environmental trade-offs ✨**

</div>

---

**Can traffic signals shorten stops while reducing CO₂ emissions and local carbon buildup?** EcoTwin tests this question in a simulated city. The original release compares six traffic controllers under matched conditions. Phase 1 & 2 add SCATS-informed demand, scalable cooperative reinforcement learning and configurable environmental objectives. The new controller is implemented and offline-tested; its live training and comparative performance remain to be validated.

[Upgrade status](#upgrade-status) · [Advanced workflow](#advanced-execution-workflow) · [Team](#development-team) · [Datasets](#datasets-and-data-sources) · [Architecture](#system-architecture) · [Technology stack](#technologies-and-tools) · [Windows setup](#run-on-windows) · [Results](#benchmark-results) · [Testing](#testing-and-reproduction)

![EcoTwin dashboard showing the SUMO road grid, live vehicles, signal directions, CO₂ heatmap and scenario controls](reports/browser_ppo.png)

*Recorded PPO simulation on a synthetic four-junction grid. The dashboard displays simulated vehicles and estimated CO₂ above background.*

## 🎯 Project mission

> **Can intelligent traffic signals reduce waiting time without increasing CO₂ emissions and local carbon buildup?**
>
> EcoTwin uses controlled simulation experiments to measure that trade-off—not assume the AI controller always wins.

<a id="upgrade-status"></a>
## 🚀 Phase 1 & 2 — Upgrade status

| Capability | Status |
|---|---|
| Existing Windows TraCI compatibility and validation popup source | Preserved in upgrade package |
| Legacy PPO, Double DQN and traffic-only PPO checkpoints | Preserved; previously reported byte-identical |
| Weekday/weekend demand profiles from Member A | Included |
| Multi-agent environment, shared PPO, reward modes and signal guard | Implemented; offline-tested |
| Shared PPO API and dashboard source | Implemented; production frontend rebuild pending |
| New trained shared PPO checkpoint and comparative results | Pending actual training and evaluation |
| Full Windows/SUMO regression and GitHub integration | Pending |

> This README describes the Phase 1 & 2 upgrade package, not necessarily the currently merged GitHub branch. The standalone favicon fix is independent. No new performance gains are claimed.

<a id="development-team"></a>
## 👥 Development team

| Member | Name | Role | Responsibilities |
|---|---|---|---|
| 01 | **Pratha** | Data and Simulation Engineer | Generate traffic demand, validate routes, build the SUMO network, extract vehicle emissions and test the dispersion model. |
| 02 | **Hemachandra** | Reinforcement Learning Engineer | Define Gymnasium observations and actions, design the reward, train PPO and Double DQN, verify saved policies, and develop the shared PPO environment, reward modes and safety constraints. |
| 03 | **Vaishnavi** | Model Evaluation and Backend Engineer | Compare controllers across matched scenarios, maintain FastAPI and WebSockets, store run history and verify simulator consistency. |
| 04 | **Mani Chandra Sai Varala** | **Team Leader · Frontend and Integration Engineer** | Build the React and Leaflet dashboard, integrate the simulator and API, review pull requests, coordinate system tests and lead the final demonstration. |

## ✨ What EcoTwin does

- **Simulate traffic.** Set grid size, demand, truck share, wind, duration and a random seed. Close the west entry to explore a changed traffic pattern.
- **Compare signal strategies.** Run fixed-time, queue-actuated, pressure-based, PPO or Double DQN control. The benchmark also includes a traffic-only PPO variant.
- **Inspect a junction.** Select a signal to see queues by direction. Pause the run to examine the requested action and the latest reward components.
- **Track environmental effects.** View total emitted CO₂ in kilograms alongside a heatmap of estimated excess concentration in mg/m³.
- **Review experiments.** Explore training returns and benchmark results, export the benchmark CSV and download local run history as JSON.

- **Scale cooperative control.** Shared PPO supports 2 × 2, 3 × 3 and 4 × 4 grids once a compatible trained checkpoint is available.
- **Use time-dependent demand.** Select constant, weekday or weekend demand, start time and demand scale.
- **Train for different objectives.** Choose Balanced, Eco, Traffic or Rush hour reward configurations during training.

<a id="datasets-and-data-sources"></a>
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

### 🌱 SCATS-informed demand integration

**[Transport Victoria — Traffic Signal Volume Data](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data)** is a good first choice for calibrating EcoTwin’s traffic demand. Start with the [November 2026 release and data dictionary](https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data/resource/147a0f24-1fe1-48fc-a5e4-aa5884e5db9f). The source is Victoria’s Department of Transport and Planning, Australia, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the provider and document transformations when sharing derived data.

The SCATS dataset records detector activations at signalized junctions in 15-minute intervals. It can capture morning peaks, evening peaks and differences between approaches that EcoTwin’s current constant demand setting misses. Member A’s processed weekday and weekend profiles are included in the advanced package. The original benchmark results below did not use these profiles. The new demand integration does not establish real-world calibration or atmospheric validation.

For further calibration and independent validation, the team should follow these steps:

1. **Pratha** — Select sites with documented detector layouts. Check site and detector IDs, daily coverage, alarms and missing intervals. Reshape V00–V95 into time slots. Avoid counting the same traffic at multiple detectors. The source lists a maximum of 24 volume detectors per site.
2. **Hemachandra** — Extend the current single-demand generator to accept a schedule per entry. Use verified approach counts as a starting estimate of flow. For example, 100 vehicles in 15 minutes correspond to 400 vehicles/hour over that interval. A congested detector can measure constrained departures, so check queues before interpreting this as arrival demand.
3. **Vaishnavi** — Split by whole dates before training. For a November pilot, use days 1–20 for calibration and training, 21–25 for tuning and 26–30 for final testing. Compare simulated and observed detector counts using mean absolute error. Keep the final dates out of tuning.
4. **Mani Chandra Sai Varala** — Label each run by data source and date. Compare the original and recalibrated policies with fixed-time control under identical held-out conditions. Review total CO₂, CO₂ per completed trip, completed and unfinished trips, waiting and peak concentration together.

**📏 How to judge improvement.** Lower detector-count error means the simulation reproduces traffic counts more closely. To claim better signal control, show that the policy also improves traffic or emissions without suppressing trip completion. Traffic counts alone cannot validate atmospheric CO₂. That requires independent concentration measurements and local weather data. For a Hyderabad-specific study, prefer validated local junction counts and matching wind observations.

<a id="system-architecture"></a>
## 🏗️ System architecture

EcoTwin uses a **modular Python application with a React dashboard**. Training and live simulation share the same city and signal rules. The legacy training workflow uses libsumo where supported; Windows uses the TraCI compatibility path. The dashboard communicates with SUMO through TraCI. The new shared PPO implementation uses NumPy and does not require Ray or PyTorch for its own training.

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

### 🤖 2. Advanced cooperative training

```mermaid
flowchart TD
    A[Member A: weekday and weekend demand profiles] --> B[SUMO city and dispersion model]
    C[Grid size, seed, wind and demand settings] --> B
    B --> D[Local and neighbouring intersection observations]
    D --> E[Shared actor: two local phase requests per agent]
    D --> F[Pooled global critic]
    E --> G[Encode local requests into joint action]
    G --> H[Signal timing guard]
    H --> B
    B --> I[Seven reward components]
    J[Reward mode] --> I
    I --> K[Rollout and generalized advantage estimation]
    F --> K
    K --> L[Clipped PPO optimization]
    L --> E
    L --> F
    L --> M[Shared PPO NPZ checkpoint and JSON log]
    M --> N[Held-out benchmark and dashboard inference]
```

| Grid | Agents | Observation shape | Local actions per agent |
|---|---:|---|---:|
| 2 × 2 | 4 | 4 × 14 | 2 |
| 3 × 3 | 9 | 9 × 14 | 2 |
| 4 × 4 | 16 | 16 × 14 | 2 |

All agents reuse one actor network. A pooled global critic estimates team value during training. This is lightweight cooperative parameter-sharing PPO, not a full research-grade MAPPO implementation. Local binary actions avoid enumerating an exponentially growing categorical joint action space, although the simulator still receives an encoded joint request.

#### Multi-objective reward

The team reward combines normalized waiting, queue, emissions, peak concentration, completed trips, switching and imbalance components. Penalties reduce reward; completed trips contribute positively.

| Component | Balanced | Eco | Traffic | Rush hour |
|---|---:|---:|---:|---:|
| Waiting | 1 | 1 | 1 | 2 |
| Queue | 1 | 1 | 1 | 2 |
| CO₂ emissions | 1 | 2 | 0 | 1 |
| Peak concentration | 1 | 2 | 0 | 1 |
| Completed trips | 1 | 1 | 1 | 2 |
| Switching | 1 | 1 | 1 | 1 |
| Imbalance | 1 | 1 | 1 | 1 |

These are training coefficients, not percentages or measured benefits. Changing the mode requires training a corresponding policy; it does not automatically alter a saved policy. The signal guard retains the legacy minimum-green threshold (7 seconds), amber interval (3 seconds) and forced-switch threshold (37 seconds, checked at decision boundaries). These are simulation rules, not certified road safety controls.

### 🖥️ 3. Live simulation and dashboard

```mermaid
flowchart TD
    UI["React and Leaflet dashboard"] -->|REST controls| API["FastAPI"]
    API -->|Start or manage run| Runner["Simulation runner"]
    Runner --> City["SUMO via TraCI"]
    City -->|One-second updates| State["Traffic state and CO₂ grid"]
    State --> Controller["Legacy or shared NumPy policy or conventional controller"]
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

<a id="technologies-and-tools"></a>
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

<a id="run-on-windows"></a>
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

Legacy learned policies use the 2 × 2 grid. Conventional controllers and the new shared PPO architecture support 3 × 3 and 4 × 4 grids; shared PPO requires a compatible trained checkpoint. The recorded benchmarks below use longer runs than this quick demo.

<a id="advanced-execution-workflow"></a>
## ⚙️ Advanced execution workflow

```mermaid
flowchart LR
    A[Back up working project] --> B[Extract advanced package]
    B --> C[Windows setup and regression tests]
    C --> D[Three-grid smoke training]
    D --> E[Full shared PPO training]
    E --> F[Held-out benchmark]
    F --> G[Rebuild dashboard]
    G --> H[Verify live run and popups]
    H --> I[Team review and pull request]
```

### Step 1 — Setup and verify

Extract the complete advanced ZIP into a separate folder. In Command Prompt at the project root:

```bat
setup.bat
call .venv\Scripts\activate.bat
set ECOTWIN_SUMO_BACKEND=traci
set LIBSUMO_AS_TRACI=
set LIBTRACI_AS_TRACI=
set SUMO_HOME=%CD%\.venv\Lib\site-packages\sumo
python -m pytest -v
```

Stop and investigate any failed tests before training.

### Step 2 — Smoke training

```bat
python -m src.train_shared_ppo --episodes 3 --grids 2 3 4 --duration 60 --profile weekday --output models/shared_smoke.npz --log reports/shared_smoke.json
```

This checks the pipeline, not policy quality.

### Step 3 — Train and evaluate

```bat
python -m src.train_shared_ppo --episodes 150 --grids 2 3 4 --duration 300 --profile mixed --mode balanced --seed 7
python -m scripts.benchmark_shared
```

Expected new outputs: `models/shared_ppo.npz`, `reports/shared_ppo.json`, `reports/shared_benchmark.csv`. Preserve the legacy checkpoints and benchmark files. Repeat training with independent seeds before drawing conclusions.

### Step 4 — Build and run the dashboard

```bat
cd frontend
npm ci
npm run build
cd ..
start.bat
```

Run npm inside `frontend`, where `package-lock.json` exists. The supplied advanced `dist` is the earlier build; rebuilding is required to expose the new source features. Use the printed URL and refresh with Ctrl+F5.

### Dashboard workflow

| Component | Working principle |
|---|---|
| Scenario controls | Select controller, grid, seed, duration, wind, demand profile and scale; validate inputs before starting |
| Live map | Render SUMO vehicles, junctions and signal states from WebSocket frames |
| Environmental heatmap | Display estimated excess CO₂ concentration in mg/m³, not measured AQI |
| Traffic and emission metrics | Track stops, completed trips, cumulative CO₂ mass and other available run statistics |
| Junction inspection | Examine queues and requested signal actions |
| Training and results | Read saved logs and benchmark outputs; distinguish legacy results from new experiments |
| History and export | Retrieve saved run summaries and export available results |
| Error popups | Present invalid input or reported request failures; verify behavior after rebuilding |

<a id="benchmark-results"></a>
## 📈 Benchmark results

> **Historical baseline only.** The following values are retained from the original README; they are not results of shared PPO or SCATS-informed training.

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

<a id="testing-and-reproduction"></a>
## 🧪 Testing and reproduction

| Command | What it checks or produces |
|---|---|
| `test_all.bat` | Runs 18 automated tests, validates generated demand, compares saved policies and checks simulator parity. |
| `replay.bat` | Replays the 90 reference cases and checks emissions, wait, completed trips and peak concentration. |
| `browser_test.bat` | Installs Playwright and Chromium, starts an isolated server and tests dashboard interactions. |
| `rebuild_ui.bat` | Installs locked frontend dependencies, checks TypeScript and builds the dashboard. Requires Node.js 24. |
| `install_training.bat` | Installs the full training and analysis dependencies. |

**✅ Verification scope.** The 18 tests, browser exercise, frontend build and 90-case replay passed in the Linux verification environment. The Windows batch scripts and Docker deployment still need native verification.

### 🧪 Phase 1 & 2 verification

The earlier upgrade preparation reported **9 offline tests passed, 0 failed and 2 SUMO integration tests skipped**. Offline coverage included observation shapes, action encoding, reward validation, signal rules, mock PPO updates, checkpoint round-tripping and reproducibility. Full live SUMO training, legacy regression on the upgraded package and the new frontend build were not verified in that environment.

```bat
python -m pytest tests/test_shared_ppo.py -v
python -m pytest tests/test_shared_sumo.py -v
python -m pytest -v
```

Do not treat skipped tests as passes. Record actual commands, versions, seeds and outcomes in the pull request. Compare total emissions, emissions per completed trip, unfinished trips, travel delay, throughput and peak concentration under matched conditions. Report variability across held-out seeds; do not assume shared PPO beats fixed timing.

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

### Advanced source changes and ownership

| File | Change | Review owner |
|---|---|---|
| `src/multi_agent_env.py` | New local observations and scalable environment | B |
| `src/shared_ppo.py` | New shared actor, pooled critic and PPO updates | B |
| `src/train_shared_ppo.py` | New training entry point | B |
| `src/reward.py` | New reward modes | B |
| `src/signal_safety.py` | New timing guard | B / A |
| `src/city.py` | Demand integration and safety hooks | A |
| `src/demand.py`, `datasets/processed/demand/*.csv` | Reuse Member A profiles and loader | A |
| `src/evaluate.py`, `scripts/benchmark_shared.py` | Shared inference and benchmark | C / B |
| `backend/main.py` | Controller and demand validation | C |
| `frontend/src/main.tsx`, `frontend/src/style.css` | Dashboard integration and preserved popup styling | D |
| `tests/test_shared_ppo.py`, `tests/test_shared_sumo.py` | New regression coverage | B / A |
| `docs/PHASE_1_2_UPGRADE.md`, `reports/phase12_verification.txt` | Execution guide and verification evidence | Team |

```bat
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/shared-ppo
```

Apply the changed-files package selectively after comparing with the latest teammate code. Stage only reviewed paths, run `git diff --cached --stat` and `git diff --cached --check`, then commit and push the branch for review. Keep legacy checkpoints unchanged. Coordinate demand CSV tracking with Member A if ignored by Git. Do not force-add raw datasets, virtual environments, local databases or node_modules. Merge only after receiving owners approve shared interfaces and tests.

## 🔭 Limitations and next experiments

EcoTwin uses synthetic routes, uniform wind and a simplified mixing layer. The concentration grid estimates excess CO₂ above background. It cannot establish health risk or predict street-level exposure in a real city.

The next experiment should integrate emissions over the entire ten-second decision interval, account for unfinished trips and repeat training with independent seeds. The new shared PPO architecture enables larger-grid experiments, but scaling benefits are not yet measured. Future work includes predictive traffic forecasting, graph-based policies, robust multi-agent training, incident handling and real-network calibration. These are proposals, not implemented Phase 1 & 2 features.

## 📚 Documentation

- [Phase 1 & 2 upgrade guide](docs/PHASE_1_2_UPGRADE.md)
- [Phase 1 & 2 verification evidence](reports/phase12_verification.txt)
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
