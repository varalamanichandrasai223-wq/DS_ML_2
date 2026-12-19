# Pull request checklist

- Attach reports/team_demo.json and versioned training logs for changed models.
- Include changes to src/env.py, src/train.py, src/predict.py, models/, tests/test_env.py only unless a shared change was agreed.
- Include seed, test command and any failure.
- Run git diff --check and ask the receiving member for review.
- Keep .venv, node_modules, local history and role launchers out of the pull request. Do not overwrite the integration folder with your ZIP.