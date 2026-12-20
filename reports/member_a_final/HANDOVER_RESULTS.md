# EcoTwin Member A — local execution results

Synthetic baseline: 264 scheduled vehicles, 8 routes, 36 trucks, zero duplicate IDs.
Phase 13.6 checks: 14/14.
Phase 13.7 checks: 16/16.
Geographical SUMO runs: 6/6.

| Scenario | Runs | Scheduled | Completed | CO2 kg | Completed travel s |
|---|---:|---:|---:|---:|---:|
| weekday_low | 1 | 1415.00 | 590.00 | 7991.75 | 271.40 |
| weekday_base | 1 | 2829.00 | 516.00 | 15867.67 | 586.60 |
| weekday_high | 1 | 4244.00 | 245.00 | 20418.03 | 412.12 |
| weekend_low | 1 | 1221.00 | 694.00 | 5173.16 | 302.54 |
| weekend_base | 1 | 2442.00 | 363.00 | 15335.64 | 380.60 |
| weekend_high | 1 | 3663.00 | 326.00 | 18804.17 | 500.60 |

Physical detector mapping and demand calibration remain unverified. OD weights, demand scale and vehicle class are assumptions. Results cover the selected time windows plus drain, not full days. See run_manifest.json, scenario_runs.csv, and individual SUMO logs.
Regression test result: consult the Windows launcher output; this collector does not independently execute tests.
