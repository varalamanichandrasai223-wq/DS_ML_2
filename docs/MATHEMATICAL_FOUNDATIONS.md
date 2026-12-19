# Mathematical Foundations

For cell width d=20 m and mixing height H=10 m, volume is 4,000 m³. Over one second, mass in kg increases by sum of vehicle mg/s divided by 1,000,000. Excess c in mg/m³ obeys ∂c/∂t = −u∂c/∂x − v∂c/∂y + K∇²c − λc + S/(d²H).

At each decision the score is −W/30 − Q/40 − w(E/200000 + Cmax/80) + A/10 − 0.03F − std(q)/20. W is current mean stopped time, Q is total halted count, E is instantaneous mg/s, A is arrivals since the last decision and F is the number of switched junctions. The imbalance term is a fairness proxy. Constants are heuristic scales. Only arrivals and switches cover the entire decision interval.

The discounted return is Σ γᵗrₜ, with γ=0.97. GAE sums (γλ)ˡδₜ₊ₗ with δ=r+γV′−V and λ=0.95. PPO maximizes the mean minimum of ρA and clip(ρ,0.8,1.2)A where ρ is the new-to-old probability ratio. The critic learns value targets and entropy encourages exploration.

Double DQN uses y=r+γ(1−done) Qtarget(s′,argmax Qonline(s′,a)). Replay samples decorrelate updates. Prediction accuracy would require a labelled correct action, which the experiment does not provide.
