# User Manual

## Five-minute review

1. Explain the question and point to the synthetic grid. Set 2×2, 400 vehicles per hour per entry, seed 92001, duration 100 and wind (2,0).
2. Run Fixed time. Click A0. Read the two queues, switch the heatmap and pause. Explain that a vehicle rate feeds the grid. Resume and wait for completion.
3. Run PPO then DQN with the same settings. Open the reward panel. Explain that the timer may override a mask. The first learned policy may take longer to load.
4. In History export JSON. In Benchmarks export CSV. Distinguish these 100-second demos from the 300-second evaluation. In Training discuss the variation in return.
5. Close with the emissions trade-off and show reports/wind.png. If live execution fails, use the recorded screenshots and label them as prior runs.
