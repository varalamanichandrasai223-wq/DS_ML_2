"""Local Phase 7 command-line workflow."""
import argparse,json
from pathlib import Path
from src.real_twin import import_osm,generate_routes,simulate,weather,PILOTS,topology

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("import"); q.add_argument("--pilot",choices=PILOTS,required=True); q.add_argument("--osm",required=True); q.add_argument("--output",required=True)
    q=sub.add_parser("routes"); q.add_argument("--network",required=True); q.add_argument("--output",required=True); q.add_argument("--count",type=int,default=200); q.add_argument("--duration",type=int,default=300); q.add_argument("--seed",type=int,default=91001); q.add_argument("--emergency",type=int,default=0); q.add_argument("--emergency-kind",choices=["ambulance","fire"],default="ambulance")
    q=sub.add_parser("run"); q.add_argument("--network",required=True); q.add_argument("--routes",required=True); q.add_argument("--pilot",choices=PILOTS,default="hitec-city"); q.add_argument("--duration",type=int,default=300); q.add_argument("--controller",choices=["fixed","adaptive"],default="fixed"); q.add_argument("--online-weather",action="store_true"); q.add_argument("--weather-cache"); q.add_argument("--incidents"); q.add_argument("--output",required=True); q.add_argument("--seed",type=int,default=91001)
    a=p.parse_args()
    if a.cmd=="import": print(json.dumps(import_osm(a.osm,a.output,a.pilot),indent=2))
    elif a.cmd=="routes":
        if not 0<=a.emergency<=a.count<=10000 or a.duration<1: p.error("Invalid demand/duration")
        generate_routes(a.network,a.output,a.count,a.duration,a.seed,a.emergency,a.emergency_kind)
    else:
        if not 1<=a.duration<=3600: p.error("Duration must be 1–3600")
        out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
        incidents=json.loads(Path(a.incidents).read_text()) if a.incidents else []
        with out.open("w",encoding="utf-8") as f:
            for frame in simulate(a.network,a.routes,a.pilot,a.duration,a.controller,weather(a.pilot,a.weather_cache,a.online_weather),incidents,a.seed):
                f.write(json.dumps(frame,allow_nan=False)+"\n")
        print(out)
if __name__=="__main__": main()
