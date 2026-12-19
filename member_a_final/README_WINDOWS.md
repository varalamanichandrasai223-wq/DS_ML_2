# EcoTwin Member A — final execution guide

Extract the ZIP into `C:\EcoTwin_A\EcoTwin_A\member_a_final` so that `RUN_FINAL_WINDOWS.bat` is directly inside that folder. Do not overwrite `src`, `simulation`, `tests`, or the existing data. The package includes the audited network archive for standalone package verification, not the raw SCATS datasets.

From the existing project CMD run:

```cmd
member_a_final\RUN_FINAL_WINDOWS.bat
```

The launcher uses the existing virtual environment, renames the earlier standalone mock utility if necessary, explicitly scopes pytest to `tests`, regenerates the original quality/demand reports, runs six geographical scenarios and writes a local handover summary. It stops at the first failure. No new installations are required if your previously verified SUMO and matplotlib are present. If a run fails, send the console error and the corresponding `reports\member_a_final\<scenario>\sumo.log`.

Expected outputs: `reports\member_a_final\route_validation.json`, `od_routes.csv`, `prepared_scenarios.csv`, `scenario_runs.csv`, `scenario_summary.csv`, five PNG graphs, `run_manifest.json`, `final_validation.json`, `HANDOVER_RESULTS.md`, and per-run route/tripinfo/summary XML and logs. `final_validation.json` must say `simulation_executed: true`, `completed_simulation_runs: 6`, `passed: true`. Do not use the prepare-only output as simulation evidence.

Optional route-only check (no SUMO execution): `python member_a_final\run_member_a.py --prepare-only --output reports\member_a_route_preview`.

Optional stronger sensitivity run: `python member_a_final\run_member_a.py --seeds 92001 92002 92003 --output reports\member_a_multiseed`. This runs 18 simulations; default is six single-seed scenarios for the deadline. Single-seed results cannot quantify uncertainty. Use `python member_a_final\verify_package.py` for offline real-network and mock-input checks.

Inputs are the original `simulation\geographical\st_kilda.net.xml`, `phase13_6\inputs\ecotwin_geo_audit.zip`, and `reports\phase13_7\provisional_demand\provisional_geo_demand_schedule.csv`. The runner checks network SHA-256 against the audit archive and validates the full 576-row schedule. No physical detector mappings are used. If network differs, do not bypass the hash check; review the network revision.

Default scenarios: weekday 16:00–18:00 and weekend 11:00–13:00, each low/base/high, with 900 seconds drain and seed 92001. All use passenger cars with HBEFA3/PC_G_EU4, imported signal programs, no teleports by waiting timeout, and no warm-up. These are assumed choices, not measured fleet composition or controller timings. CO2 is summed from the emissions device including unfinished inserted trips; not ambient concentration. Travel/waiting averages cover completed trips only. Insertion waiting is not road queue length. The imported network includes roads beyond the requested bounding box; terminal edges are graph endpoints, not verified boundary count stations. Cross-day comparisons confound clock time and day type; compare demand levels within day type. Inspect SUMO logs for route errors, collisions, gridlock or other warnings; numerical checks alone do not establish real-world accuracy.

Handover: preserve `reports/quality.json`, `reports/demand.csv`, the environment freeze, the 44-test console output, both geographical audit JSONs, the local duplicate-screening CSV if present, and final results. Share the separate geographical extension with Members B/C/D as optional; do not change the synthetic environment observation/action interfaces. Coordinate with team before modifying shared files. On the assigned `feature/data-simulation` branch, inspect `git status` and `git diff --check`; stage only agreed source, tests, small metadata and reports. Do not commit `.venv`, raw 1GB datasets, large configuration archives, node_modules or local credentials. Attach report and reproducibility evidence to the PR against develop. Team integration and PR approval are not performed by this package.
