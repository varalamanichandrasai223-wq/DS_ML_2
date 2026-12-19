# Dispersion Model Guide

The array starts at zero excess. For each second src.city.advance uses upwind advection and centered diffusion with K=8 m²/s and first-order loss 0.002/s. The substep count is max(1, ceil(((|u|+|v|)/20 + 4K/400 + loss)/0.9)). This keeps the explicit update coefficients nonnegative.

A zero exterior allows no excess inflow and permits mass to leave. With no source, no losses and an interior pulse away from the boundary, the tests check total mass and centroid motion. At 4,000 mg/s for one second a previously empty cell gains 1 mg/m³ in the one-step case. reports/wind.png shows the same fixed-time trajectory with two wind settings.

There is no ambient background offset, temperature model, vertical profile or building geometry. The 50 mg/m³ threshold is an illustrative display cutoff. CO₂ cannot substitute for NOx, particulate matter, smog or health exposure.
