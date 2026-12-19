# Architecture Decisions

## ADR 1 · One local service

A modular monolith keeps the runner, SQLite and REST routes in one worker. A notebook can inspect training but cannot serve ongoing sessions reliably. Splitting into microservices would add synchronization and deployment work for four students. The cost is one active run and shared visibility for every connected tab. Only run locally.

## ADR 2 · Two simulator adapters

TraCI isolates live SUMO from the web process. libsumo avoids socket overhead during training but supports only one active environment per process here. See scripts/parity.py for the cross-check.

## ADR 3 · Explicit physical units

Mass is accumulated before wind acts. A separate excess concentration grid supplies the localized penalty. A cell can cool down because mass leaves the domain even if the engine emits the same amount. Therefore display both measures and throughput.

## ADR 4 · Discrete centralized control

Four binary choices give 16 joint requests. A small dense network is easy to inspect. At sixteen intersections there would be 65,536 choices, so larger grids use conventional controllers. A shared local policy is a future experiment.
