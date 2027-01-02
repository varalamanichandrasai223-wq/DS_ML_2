"""Isolated SUMO worker for the Phase 7 visualization."""
import json,sys
from pathlib import Path
from backend.phase7_graphics import save_meta,read_meta
from src.real_twin import generate_routes,simulate,weather,Weather

def main(p):
    cfg=json.loads((p/"config.json").read_text(encoding="utf-8"));m=read_meta(p);cancel=lambda:(p/"cancel").exists()
    try:
        m["status"]="running";save_meta(p,m)
        if cancel():m["status"]="cancelled";return
        routes=cfg["routes"]
        if not routes:
            routes=p/"routes.rou.xml"
            generate_routes(cfg["net"],routes,cfg["demand"],cfg["duration"],cfg["seed"],cfg["emergency"],cfg["emergency_kind"])
        w=weather(cfg["pilot"],p/"weather.json",cfg["online_weather"],Weather(wind_speed=cfg["wind_speed"],wind_direction=cfg["wind_direction"],mixing_height=cfg["mixing_height"]))
        incidents=[{"lane":cfg["incident_lane"],"start":cfg["incident_start"],"end":cfg["incident_end"],"kind":"closure"}] if cfg["incident_lane"] else []
        if cancel():m["status"]="cancelled";return
        stream=simulate(cfg["net"],routes,cfg["pilot"],cfg["duration"],cfg["controller"],w,incidents,cfg["seed"],step=2,cancel=cancel)
        try:
            with (p/"frames.jsonl").open("w",encoding="utf-8") as f:
                for frame in stream:
                    f.write(json.dumps(frame,allow_nan=False)+"\n");f.flush()
        finally:stream.close()
        m["status"]="cancelled" if cancel() else "complete"
    except Exception as exc:m.update(status="failed",error=str(exc));raise
    finally:save_meta(p,m)
if __name__=="__main__":main(Path(sys.argv[1]))
