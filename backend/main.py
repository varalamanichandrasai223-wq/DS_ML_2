import os
"""Local single-worker application. One SUMO session at a time."""

import asyncio, json, sqlite3, threading, time, logging, uuid
from typing import Literal
from pathlib import Path
from contextlib import closing, asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from src.evaluate import run


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: Literal["fixed", "pressure", "actuated", "ppo", "dqn", "shared_ppo"] = "fixed"
    demand: int = Field(400, ge=0, le=1200)
    seed: int = Field(91001, ge=1, le=2147483646)
    duration: int = Field(300, ge=10, le=1800, multiple_of=10)
    u: float = Field(2, ge=-12, le=12)
    v: float = Field(0, ge=-12, le=12)
    n: int = Field(2, ge=2, le=4)
    truck: float = Field(0.1, ge=0, le=1)
    demand_profile: Literal["weekday","weekend"] | None = None
    start_time: str = Field("08:00", pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    demand_scale: float = Field(1.,ge=0,le=3)
    closure: bool = False
    weight: float = Field(1, ge=0, le=3)


lock = threading.Lock()
worker = None
status = "Idle"
frame = {}
sid = ""
error = ""


def db():
    con = sqlite3.connect(os.getenv("ECOTWIN_DB","history.sqlite"))
    con.execute(
        "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, payload TEXT)"
    )
    return con


def simulate(cfg):
    global status, frame, error
    try:
        with closing(run(**cfg, live=True)) as stream:
            for data in stream:
                while status == "Paused":
                    time.sleep(0.1)
                if status == "Stopping":
                    break
                frame = data
                time.sleep(0.12)
        end = "Stopped" if status == "Stopping" else "Complete"
        with closing(db()) as con:
            con.execute(
                "INSERT INTO sessions VALUES (?,?)",
                (
                    sid,
                    json.dumps(
                        dict(
                            id=sid,
                            config=cfg,
                            status=end,
                            time=frame.get("time", 0),
                            metrics=frame.get("metrics", {}),
                        )
                    ),
                ),
            )
            con.commit()
        status = end
    except Exception as exc:
        logging.exception("Simulation error")
        status = "Failed"
        error = str(exc)


@asynccontextmanager
async def lifespan(app):
    global status
    yield
    if worker and worker.is_alive():
        status = "Stopping"
        await asyncio.to_thread(worker.join, 20)


app = FastAPI(title="EcoTwin", lifespan=lifespan)


@app.get("/api/v1/health")
def health():
    return {"ok": True}


@app.get("/api/v1/state")
def state():
    return dict(id=sid, status=status, error=error, **frame)


@app.post("/api/v1/start")
def start(cfg: Scenario):
    global worker, sid, frame, status, error
    with lock:
        if worker and worker.is_alive():
            raise HTTPException(409, "A simulation is active")
        if cfg.name in ["ppo", "dqn"] and (
            cfg.n != 2 or not Path("models/" + cfg.name + ".npz").exists()
        ):
            raise HTTPException(422, "Select a 2×2 grid and a trained checkpoint")
        if cfg.name == "shared_ppo":
            try:
                from src.shared_ppo import SharedPPO
                SharedPPO.load()
            except Exception as exc:
                raise HTTPException(422, "Train or supply a compatible shared PPO checkpoint first") from exc
        if cfg.demand_profile:
            from src.demand import DemandProfile
            try:
                DemandProfile(cfg.demand_profile,cfg.start_time,cfg.demand_scale)
            except (ValueError,OSError) as exc:
                raise HTTPException(422,str(exc)) from exc
        sid = uuid.uuid4().hex
        status = "Running"
        frame = {}
        error = ""
        worker = threading.Thread(
            target=simulate, args=(cfg.model_dump(),), daemon=True
        )
        worker.start()
        return {"id": sid}


@app.post("/api/v1/control/{session}/{action}")
def control(session: str, action: Literal["pause", "resume", "stop"]):
    global status
    with lock:
        if sid != session or status not in ["Running", "Paused"]:
            raise HTTPException(409, "Session is inactive")
        status = {"pause": "Paused", "resume": "Running", "stop": "Stopping"}[action]
        return state()


@app.get("/api/v1/history")
def history():
    with closing(db()) as con:
        return [
            json.loads(r[0])
            for r in con.execute(
                "SELECT payload FROM sessions ORDER BY rowid DESC LIMIT 100"
            )
        ]


@app.get("/api/v1/results")
def results():
    def read(key):
        f = Path("reports/" + key + ".json")
        return json.loads(f.read_text()) if f.exists() else []

    return dict(
        summary=read("summary"),
        advanced={"shared_ppo":Path("models/shared_ppo.npz").exists(),
                  "training":read("shared_ppo")},
        training={k: read(k) for k in ["ppo", "dqn"]},
        models=[k for k in ["ppo", "dqn"] if Path("models/" + k + ".npz").exists()],
    )


@app.get("/api/v1/csv")
def csv():
    if not Path("reports/results.csv").exists():
        raise HTTPException(404, "Run evaluation first")
    return FileResponse("reports/results.csv", filename="results.csv")


@app.websocket("/api/v1/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    try:
        last = None
        while True:
            data = state()
            key = (sid, status, data.get("time"), error)
            if last != key:
                await socket.send_json(data)
                last = key
            try:
                await asyncio.wait_for(socket.receive_text(), 0.09)
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        pass


if Path("frontend/dist").exists():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True))
