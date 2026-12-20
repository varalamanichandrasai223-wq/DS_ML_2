# Viva Preparation

1. What does the twin represent? A synthetic grid with simulated vehicles, signals and a concentration field.
2. Why SUMO? It provides vehicle movement and emission rates at each tick.
3. Why can concentration fall while total mass rises? Wind transports prior emissions out of the domain.
4. How does the agent act? It requests four binary directions every ten seconds.
5. What is a reward? A scalar trade-off between traffic, carbon, arrivals and timing costs.
6. What does PPO clip? The likelihood ratio contribution to the surrogate objective.
7. Why Double DQN? Choosing and evaluating the next action separately can reduce overestimation.
8. Why keep fixed time? It achieved the lowest mean mass here and tests whether learning adds value.
9. Why separate training and serving? Training runs as fast as possible. Serving paces snapshots for viewers.
10. How does the API handle overlapping starts? A lock and active worker check reject the second request.
11. What does the heatmap omit? Buildings, ambient background, vertical flow and chemical reactions.
12. Does observation sensitivity prove causation? No. The dashboard reports action and score components only.
13. Why can stop duration improve while travel time worsens? Moving slowly or repeatedly stopping can shorten each current stop while delaying arrival.
14. Why is one training seed insufficient? Different initialization and exploration can produce different policies.
15. What would you change first? Integrate all ten seconds of emission costs and track unmet demand.
