# Phase 13.7 — Windows integration (no modifications to existing code)

Extract this ZIP into a NEW folder `C:\EcoTwin_A\EcoTwin_A\phase13_7`.
Keep the already verified Phase 13.6 inputs and reports in their existing locations. The previous engineering archive on your computer is named `verified_structure_configurations.zip` (without (1)). This script checks its content hash, not its name.

Run in your existing Command Prompt:
```cmd
cd /d C:\EcoTwin_A\EcoTwin_A
.venv\Scripts\activate
python -m py_compile phase13_7\scripts\verify_geo_detector_identity.py
python phase13_7\scripts\verify_geo_detector_identity.py --phase136 reports\phase13_6 --audit-zip phase13_6\inputs\ecotwin_geo_audit.zip --config-zip "phase13_6\inputs\verified_structure_configurations.zip" --output reports\phase13_7 --train-dir datasets\processed\train
type reports\phase13_7\phase13_7_validation.json
python -m scripts.run_safe_tests
```
This command runs the static audit AND training-only duplicate screening using pandas/pyarrow already installed. It does not import libsumo, run SUMO, delete data, or change simulation algorithms. If Parquet reading fails or you want to run only the static audit, omit `--train-dir datasets\processed\train` and use a fresh output folder if a prior optional screen exists. If your configuration archive actually has (1) in its name, use its exact path instead.

Expected: 142 investigated alternatives (60 straight-name transitions, 30 turn-linked, 52 no bounded path), 57 exact reviewed pairs, 79 observed decisions, 42 shared candidate lane records, 2 cross-site lane records, 27 site 2302 candidate nodes (25 shared with 2301), all 16 checks true, 0 physical approvals. With training supplied expected screening coverage is 814 pairs; actual near-identical pair count is unknown until your data run. 44 regression tests should still pass as in the existing safe launcher. The static report included in the ZIP was generated without the real Parquet files.

## Optional Phase 14 preparation (no simulation changes)
To generate a network-wide scenario schedule:
```cmd
python phase13_7\scripts\build_provisional_geo_schedule.py --traffic-patterns reports\training_traffic_patterns.csv --network-base-rate 800 --output reports\phase13_7\provisional_demand
type reports\phase13_7\provisional_demand\provisional_geo_schedule_summary.json
```
800 veh/h is an assumed network-wide pilot baseline, NOT observed demand. Schedule rows: 576. The script reads 20 training days only; outputs rates, no routes, no detector mapping, no calibrated simulation.

## Files
- alternative_road_name_investigation.csv — all 142 rows, directed connection chains, name relation and no approvals.
- refined_exact_identity_review.csv — 57 shortlisted pairs, 2 priority candidates, shared-lane ambiguity.
- site2302_approach_edge_reconciliation.csv — 22 arm/edge records including all candidate pairs.
- site2302_signal_fragment_inventory.csv — 27 candidate nodes, cross-site distances, traffic light link IDs and short edges.
- candidate_lane_collision_risk.csv — 42 candidate lane overlaps (not proven duplicates).
- observed_detector_duplicate_risk.csv / detector_identity_decisions.csv — all 79 observed detectors, disposition and evidence requirements.
- phase13_7_validation.json — 16 checks, source hashes and status.
- training_duplicate_series_screen.csv — only generated on your system with --train-dir.
- ENGINEERING_CLOSURE.md — site findings, calibration limits and Phase 14 strategy.
- validation_run.txt — actual static run and mock-only optional path test results.

Send the final JSON and the output of the safe test command. Keep reports/phase13_6; do not overwrite or replace the synthetic simulation.
