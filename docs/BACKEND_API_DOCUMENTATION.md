# Backend Api Documentation

All paths below start with /api/v1. Visit /docs for live request schemas. Start with POST /start and JSON {"name":"ppo","duration":100,"seed":92001}. Save the returned id. Use POST /control/{id}/pause, /resume or /stop with the same prefix. A concurrent start or stale ID returns 409. Invalid settings or an unavailable model return 422.

GET /health checks HTTP availability. GET /state returns the latest snapshot. Connect to ws://127.0.0.1:8000/api/v1/ws to receive state changes. GET /results supplies recorded comparisons and available model names. GET /history lists at most 100 saved summaries. GET /csv exports benchmark runs.

A worker owns SUMO and writes summary JSON to SQLite on stop or completion. The server broadcasts only the latest state. A new connection recovers the current snapshot. Session IDs prevent accidental stale control but do not authenticate viewers. Keep the service on loopback.
