# System Architecture

The runner owns one City and publishes snapshots. Training uses in-process libsumo for speed. Live runs launch SUMO with TraCI. Both use the same one-second transition and 10-second decision rule. The map consumes snapshots without training or controlling a signal directly.

## System

[Open SVG](architecture/System.svg)


```mermaid
flowchart TD
 N6["Route generator"] --> N7["SUMO"]
 N7["SUMO"] --> N1["Emissions grid"]
 N1["Emissions grid"] --> N3["Observation"]
 N7["SUMO"] --> N3["Observation"]
 N3["Observation"] --> N0["Controller"]
 N0["Controller"] --> N4["Phase timing"]
 N4["Phase timing"] --> N7["SUMO"]
 N7["SUMO"] --> N2["FastAPI"]
 N2["FastAPI"] --> N5["React map"]
```
## Modules

[Open SVG](architecture/Modules.svg)


```mermaid
flowchart TD
 N1["city.py"] --> N2["env.py"]
 N2["env.py"] --> N5["train.py"]
 N5["train.py"] --> N3["evaluate.py"]
 N1["city.py"] --> N3["evaluate.py"]
 N3["evaluate.py"] --> N0["backend/main.py"]
 N0["backend/main.py"] --> N4["main.tsx"]
```
## Data flow

[Open SVG](architecture/Data_flow.svg)


```mermaid
flowchart TD
 N4["Vehicle rate"] --> N0["Cell source"]
 N5["Wind"] --> N1["Grid update"]
 N0["Cell source"] --> N1["Grid update"]
 N1["Grid update"] --> N3["Peak penalty"]
 N1["Grid update"] --> N2["Map overlay"]
```
## RL lifecycle

[Open SVG](architecture/RL_lifecycle.svg)


```mermaid
flowchart TD
 N4["Reset"] --> N2["Observe"]
 N2["Observe"] --> N3["Request phase"]
 N3["Request phase"] --> N0["Advance ten seconds"]
 N0["Advance ten seconds"] --> N5["Score"]
 N5["Score"] --> N2["Observe"]
 N5["Score"] --> N1["Episode end"]
```
## Training

[Open SVG](architecture/Training.svg)


```mermaid
flowchart TD
 N3["Seed"] --> N5["libsumo"]
 N5["libsumo"] --> N0["Gymnasium"]
 N0["Gymnasium"] --> N2["RLlib policy"]
 N2["RLlib policy"] --> N1["NPZ weights"]
 N2["RLlib policy"] --> N4["TensorBoard"]
```
## Inference

[Open SVG](architecture/Inference.svg)


```mermaid
flowchart TD
 N5["Weights"] --> N2["Policy"]
 N4["State vector"] --> N2["Policy"]
 N2["Policy"] --> N0["Bit mask"]
 N0["Bit mask"] --> N1["Green timer"]
 N1["Green timer"] --> N3["SUMO"]
```
## API order

[Open SVG](architecture/API_order.svg)

```mermaid
sequenceDiagram
 participant UI
 participant API
 participant Worker
 UI->>API: Start scenario
 API->>Worker: Create City
 loop Each published second
  Worker->>API: Latest frame
  API->>UI: WebSocket snapshot
 end
 Worker->>API: Persist summary
 UI->>API: Get history
```
## Storage

[Open SVG](architecture/Storage.svg)

```mermaid
erDiagram
 SESSIONS {
  TEXT id PK
  TEXT payload
 }
```
One SQLite row per completed or stopped run. Configuration and metrics are embedded JSON objects.
## Dependencies

[Open SVG](architecture/Dependencies.svg)


```mermaid
flowchart TD
 N3["React"] --> N1["HTTP and socket"]
 N1["HTTP and socket"] --> N0["FastAPI"]
 N0["FastAPI"] --> N4["Runner"]
 N4["Runner"] --> N6["TraCI"]
 N4["Runner"] --> N2["RLlib"]
 N2["RLlib"] --> N5["Torch"]
```
## Deployment

[Open SVG](architecture/Deployment.svg)


```mermaid
flowchart TD
 N3["Node build"] --> N6["Static assets"]
 N6["Static assets"] --> N4["Python container"]
 N0["Browser"] --> N2["Local port 8000"]
 N2["Local port 8000"] --> N4["Python container"]
 N4["Python container"] --> N1["History volume"]
 N4["Python container"] --> N5["SUMO process"]
```
