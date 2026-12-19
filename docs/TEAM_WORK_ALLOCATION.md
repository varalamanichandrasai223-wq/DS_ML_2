# Team handover

# Member 1 · Data and SUMO

Generate traffic, validate route IDs and simulate the CO₂ field. Check that wind transports mass in the expected direction.

Owned paths – src/city.py, simulation/, scripts/check_data.py, tests/test_city.py. Treat the remaining code as shared reference material. Branch from develop to feature/data-simulation.

# Member 2 · Reinforcement learning

Inspect the 26 observations, 16 joint requests and seven reward terms. Compare saved policies before changing training.

Owned paths – src/env.py, src/train.py, src/predict.py, models/, tests/test_env.py. Treat the remaining code as shared reference material. Branch from develop to feature/reinforcement-learning.

# Member 3 · Evaluation and API

Compare live TraCI with libsumo. Start the app and inspect /docs, /api/v1/health and /api/v1/history after a run.

Owned paths – src/evaluate.py, backend/, scripts/analyze.py, scripts/parity.py, tests/test_backend.py. Treat the remaining code as shared reference material. Branch from develop to feature/evaluation-backend.

# Team lead · Frontend and integration

Verify the compiled dashboard, inspect WebSocket updates and run the browser test. Review changes from A, B and C.

Owned paths – frontend/, tests/browser.py, tests/test_integration.py, scripts/launch.py, scripts/browser_check.py and launch scripts. Treat the remaining code as shared reference material. Branch from develop to feature/frontend-integration.