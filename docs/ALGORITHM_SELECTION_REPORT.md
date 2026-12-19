# Algorithm Selection Report

PPO is the assignment’s primary stochastic actor–critic. A single rollout supports several clipped updates. It can optimize a weighted reward but noisy episode returns and deterministic action repetition remain problems. DQN reuses transitions for the 16 actions. Double Q separates action choice from target evaluation and a dueling head separates state value from relative action preference. SAC usually targets continuous actions and a discrete adaptation adds complexity without solving the observed objective mismatch.

Fixed timing alternates every 30 seconds. Queue actuation selects the larger stopped queue. Simplified max pressure subtracts downstream stopped vehicles by direction. Both hold the previous request on ties. These are essential checks against learning an inferior rule.

A centralized controller observes all junctions. Multi-agent parameter sharing and graph encoders could scale further. There is no centralized critic with decentralized execution in this release. No MAPPO performance claim is justified.
