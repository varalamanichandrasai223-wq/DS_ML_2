# Pull request checklist

- Attach Parity console output, reports/results.csv and reports/paired.csv.
- Include changes to src/evaluate.py, backend/, scripts/analyze.py, scripts/parity.py, tests/test_backend.py only unless a shared change was agreed.
- Include seed, test command and any failure.
- Run git diff --check and ask the receiving member for review.
- Keep .venv, node_modules, local history and role launchers out of the pull request. Do not overwrite the integration folder with your ZIP.