# Pull request checklist

- Attach reports/quality.json and reports/demand.csv.
- Include changes to src/city.py, simulation/, scripts/check_data.py, tests/test_city.py only unless a shared change was agreed.
- Include seed, test command and any failure.
- Run git diff --check and ask the receiving member for review.
- Keep .venv, node_modules, local history and role launchers out of the pull request. Do not overwrite the integration folder with your ZIP.