# Pull request checklist

- Attach Browser test log, screenshots and the combined test log.
- Include changes to frontend/, tests/browser.py, tests/test_integration.py, scripts/launch.py, scripts/browser_check.py and launch scripts only unless a shared change was agreed.
- Include seed, test command and any failure.
- Run git diff --check and ask the receiving member for review.
- Keep .venv, node_modules, local history and role launchers out of the pull request. Do not overwrite the integration folder with your ZIP.