# Final Project Report

## Abstract and intended use

EcoTwin asks whether changing green time can reduce queues without increasing carbon emissions or moving a hotspot downwind. A digital twin here is a synthetic road network whose state SUMO advances each second. There is no live municipal connection.

A beginner can compare two runs by keeping the seed and demand fixed. Watch the white vehicle markers and click a junction to inspect both queues. A programmer can trace each vehicle’s CO₂ rate to its grid cell and then follow the changing concentration into the controller. A researcher can rerun paired scenarios and compare their uncertainty.

An urban planning student can test whether a signal rule deserves further study. A fleet analyst can examine how truck fraction changes simulated mass. Neither should infer public health exposure, a citywide saving or a deployment recommendation from these results.

## Literature and existing methods

- [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) introduces clipped policy updates.
- [van Hasselt et al., Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) motivates separate selection and evaluation.
- [SUMO vehicle values](https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html) documents rates and waiting time.
- [SUMO emission models](https://sumo.dlr.de/docs/Models/Emissions.html) describes vehicle class assumptions.

# Algorithm Selection Report

PPO is the assignment’s primary stochastic actor–critic. A single rollout supports several clipped updates. It can optimize a weighted reward but noisy episode returns and deterministic action repetition remain problems. DQN reuses transitions for the 16 actions. Double Q separates action choice from target evaluation and a dueling head separates state value from relative action preference. SAC usually targets continuous actions and a discrete adaptation adds complexity without solving the observed objective mismatch.

Fixed timing alternates every 30 seconds. Queue actuation selects the larger stopped queue. Simplified max pressure subtracts downstream stopped vehicles by direction. Both hold the previous request on ties. These are essential checks against learning an inferior rule.

A centralized controller observes all junctions. Multi-agent parameter sharing and graph encoders could scale further. There is no centralized critic with decentralized execution in this release. No MAPPO performance claim is justified.

# Architecture Decisions

## ADR 1 · One local service

A modular monolith keeps the runner, SQLite and REST routes in one worker. A notebook can inspect training but cannot serve ongoing sessions reliably. Splitting into microservices would add synchronization and deployment work for four students. The cost is one active run and shared visibility for every connected tab. Only run locally.

## ADR 2 · Two simulator adapters

TraCI isolates live SUMO from the web process. libsumo avoids socket overhead during training but supports only one active environment per process here. See scripts/parity.py for the cross-check.

## ADR 3 · Explicit physical units

Mass is accumulated before wind acts. A separate excess concentration grid supplies the localized penalty. A cell can cool down because mass leaves the domain even if the engine emits the same amount. Therefore display both measures and throughput.

## ADR 4 · Discrete centralized control

Four binary choices give 16 joint requests. A small dense network is easy to inspect. At sixteen intersections there would be 65,536 choices, so larger grids use conventional controllers. A shared local policy is a future experiment.

# Dataset Documentation

All demand is synthetic. Run python -m src.city and python scripts/check_data.py. The demo uses independent per-entry Bernoulli draws with probability demand/3600 each second. Seed 1 produced 264 scheduled vehicles including 36 trucks on eight routes. Vehicles travel straight across the grid. Blocking west entry 0 suppresses its arrivals and does not reroute them.

Validate route IDs, departure range, vehicle class and duplicates before training. Reject invalid rows instead of imputing physical quantities. Review reports/eda.csv for outliers, especially peak concentration. Large values remain in the experiment. Training RNG seeds 7–256 select separate traffic seeds below 90000. Final evaluation uses 92001–92005. Pilot results use 91001–91003.

Optional future sources include [OpenStreetMap extracts](https://download.geofabrik.de/) under ODbL with attribution and [NASA POWER](https://power.larc.nasa.gov/) for weather. Check provider terms, location, time alignment and units before import. Neither source supplied these results.

# Mathematical Foundations

For cell width d=20 m and mixing height H=10 m, volume is 4,000 m³. Over one second, mass in kg increases by sum of vehicle mg/s divided by 1,000,000. Excess c in mg/m³ obeys ∂c/∂t = −u∂c/∂x − v∂c/∂y + K∇²c − λc + S/(d²H).

At each decision the score is −W/30 − Q/40 − w(E/200000 + Cmax/80) + A/10 − 0.03F − std(q)/20. W is current mean stopped time, Q is total halted count, E is instantaneous mg/s, A is arrivals since the last decision and F is the number of switched junctions. The imbalance term is a fairness proxy. Constants are heuristic scales. Only arrivals and switches cover the entire decision interval.

The discounted return is Σ γᵗrₜ, with γ=0.97. GAE sums (γλ)ˡδₜ₊ₗ with δ=r+γV′−V and λ=0.95. PPO maximizes the mean minimum of ρA and clip(ρ,0.8,1.2)A where ρ is the new-to-old probability ratio. The critic learns value targets and entropy encourages exploration.

Double DQN uses y=r+γ(1−done) Qtarget(s′,argmax Qonline(s′,a)). Replay samples decorrelate updates. Prediction accuracy would require a labelled correct action, which the experiment does not provide.

## Results and interpretation

Six controllers ran for 300 seconds on each of five matched seeds in three scenarios. Normal uses 400 vehicles/hour/entry with 2 m/s eastward wind. Calm removes wind. Peak uses 700 and 5 m/s westward wind, so its difference combines two changes. All have ten percent expected truck share. Each trained variant saw 7,500 decisions.

|Scenario|Controller|CO₂ kg ± SD|Wait s|Trips|Peak mg/m³|
|---|---|---|---|---|---|
|normal|fixed|44.32 ± 3.71|2.90|212.2|59.84|
|normal|actuated|51.63 ± 6.45|0.79|208.4|70.31|
|normal|pressure|49.59 ± 5.79|0.96|210.6|68.73|
|normal|ppo|51.38 ± 5.33|3.21|192.4|62.75|
|normal|dqn|49.97 ± 5.90|0.76|209.2|66.98|
|normal|traffic|48.97 ± 7.81|1.03|208.2|69.98|
|peak|fixed|97.33 ± 5.59|3.81|355.8|66.22|
|peak|actuated|112.58 ± 7.27|1.44|290.4|73.67|
|peak|pressure|109.57 ± 7.90|1.48|287.8|71.99|
|peak|ppo|105.50 ± 6.03|3.53|240.6|69.62|
|peak|dqn|106.62 ± 8.46|1.50|270.4|62.87|
|peak|traffic|97.83 ± 5.11|1.11|278.4|57.88|
|calm|fixed|44.32 ± 3.71|2.90|212.2|90.70|
|calm|actuated|51.63 ± 6.45|0.79|208.4|118.15|
|calm|pressure|49.59 ± 5.79|0.96|210.6|112.78|
|calm|ppo|51.63 ± 5.57|3.47|191.2|116.21|
|calm|dqn|49.78 ± 5.79|0.73|209.8|113.30|
|calm|traffic|48.11 ± 6.83|0.93|211.6|112.72|

Normal demand DQN minus fixed time yielded −2.14 s current stop duration (paired 95% t interval −2.30 to −1.98) and +5.64 kg CO₂ (+2.70 to +8.59). Trips fell by 3.0 on average. Mean completed trip time increased from 47.75 to 49.32 seconds. A shorter current stop does not demonstrate faster journeys.

Fixed timing minimized mean mass across all scenarios. PPO did not establish a joint improvement. Removing environmental penalties produced lower mean mass than multi-objective PPO in all three conditions. Instantaneous emission penalties can miss acceleration between decisions. The next experiment should integrate emissions across each action interval and penalize unfinished demand.

Pilot PPO held one direction too long. After a shared maximum timer and longer training, average current stop time was lower, but the evaluation seeds changed too. This is not a controlled estimate of the timer effect. The last 50 PPO training returns averaged −67.39 versus −65.11 initially. Convergence is unproven.

See reports/paired.csv for unadjusted paired intervals and pareto.csv for nondominated mean wait, mass and peak. Five seeds quantify scenario variation, not retraining uncertainty. All checkpoints use one training seed sequence. The displayed numbers are simulation evidence only.

## Conclusion

Use fixed time as the reference for further work. DQN is useful for examining shorter stops, with a measured carbon cost.

# Limitations And Future Scope

This benchmark assumes straight routes, one-second updates, empty starts, homogeneous wind and coarse mixing. Departures can be delayed by congestion. Trips still on the road at 300 seconds are excluded from mean travel time. Count demanded and unfinished journeys in the next protocol. Add a warm-up period and repeated policy training seeds before generalizing.

Next test interval-integrated emissions, a throughput floor and a separate validation set. Then examine measured wind, turning routes, larger multi-agent grids, graph encoders, systematic tuning and pollutant-specific dispersion. No GNN, MAPPO, NSGA-II, full CFD, real sensor validation or city deployment is included.
