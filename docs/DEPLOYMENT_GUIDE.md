# Windows quick start

Use Python 3.12 x64. Extract all files, run setup.bat once and start.bat to launch. See [WINDOWS.md](../WINDOWS.md). The Linux instructions below are optional.

# Deployment Guide

For Docker Desktop with Linux containers or Docker Engine with Compose v2 run docker compose up --build from the combined root. Visit http://127.0.0.1:8000/docs and /api/v1/health before starting a short scenario. Run docker compose logs ecotwin to diagnose errors. Stop with docker compose down. SQLite lives in a named volume. Rebuild after changing model files.

This workflow is supplied for verification. Docker was unavailable during testing. Prefer the verified Python setup for the first rehearsal. Keep one worker, local binding and a trusted user. Public hosting requires authentication, per-user storage and isolated workers.
