# Reinforcement Learning Guide

The Gymnasium Env returns 26 float32 values. For each sorted junction A0, A1, B0, B1 the features are asinh of each queue divided by five, direction, age divided by 60 and local concentration divided by 50. Global inputs are stop duration/30, emission rate/200000, two wind components/5, vehicle count/100 and mean speed/14. Apply tanh to the whole vector.

Action 5 is binary 0101. Bits 0 and 2 request east–west at A0 and B0. Other bits request north–south. The phase timer may override the request. After ten ticks the environment returns the next state, scalar reward, episode end at 300 seconds, false truncation and components. Each episode begins empty. Finite-horizon termination uses a zero value bootstrap.

RLlib TorchPolicy classes supply networks, action distributions and learning. The Python loop owns sampling and replay. No Ray cluster is required. The traffic ablation zeros the environmental penalties while retaining concentration features.
