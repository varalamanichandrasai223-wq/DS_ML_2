# Github Collaboration Guide

Use an approved private repository. If starting locally, run git init -b main, inspect git status, stage reviewed files with git add . and commit with git commit -m "Initialize EcoTwin reference implementation". Create develop with git switch -c develop. Set the approved remote before any authorized push. Each teammate branches from develop using git switch -c feature/data-simulation or their own branch from TEAM_WORK_ALLOCATION.md.

Extract personal ZIPs outside the checkout. Compare owned paths with git diff --no-index before copying edits. Do not overwrite shared modules from a stale archive. Run git diff --check, stage only owned paths and commit an accurate summary such as test(city) followed by the actual change. Open a pull request to develop with inputs, evidence, risk and rollback. Ask the upstream owner to review changes to shared schemas.

Fetch updates with git fetch origin. Merge origin/develop on the feature branch. Resolve conflicts by checking both implementations and testing the common case. Use git merge --abort to back out if needed. Merge into main after a clean build and integrated tests. Tag reviewed releases using semantic versions. No fabricated contributor history.
