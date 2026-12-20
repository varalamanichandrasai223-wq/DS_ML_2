# Windows team edition validation

The Linux-based verification of this release passed 18 pytest cases. Five integration cases check compiled assets, benchmark exports and fixed, PPO and DQN frame structure. The browser exercise and 90-case replay passed. See reports/pytest.txt, reports/browser_test.txt and reports/replay_check.txt. Native Windows batch scripts remain untested.

# Testing Report

The clean Linux run passed 18 pytest cases. A TestClient dependency emitted a deprecation warning. The suite covers transport direction, zero source, interior mass, unit conversion, seeded demand, grid changes, signal reversal, observation bounds, invalid actions, termination, loaded policies, empty metrics, API validation, socket delivery, concurrent start rejection and persistence.

The first reversal assertion checked second 51, after a second legal switch. The corrected test observes second 45. No controller setting changed for this test. The production React build passed. A Chromium run exercised fixed, PPO and DQN for 100 s, pause/resume, completed history, training and benchmark views. The screenshots show individual 70-second snapshots. scripts/parity.py also matched both engines to 1e-6 for four metrics over 100 seconds.

Unverified cases include Docker build, native Windows, GPU, extended memory soak, simultaneous viewers under load and live network outages. A successful local run establishes only the tested scope.
