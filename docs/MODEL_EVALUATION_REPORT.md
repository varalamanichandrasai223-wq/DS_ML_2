# Model Evaluation Report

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
