"""Opt-in real-network simulation. Existing grid models are intentionally unchanged."""
from __future__ import annotations
import argparse, hashlib, heapq, json, math, os, random, shutil, subprocess, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
import numpy as np

PILOTS = {"hitec-city": (17.435,78.365,17.463,78.395),
          "gachibowli": (17.425,78.325,17.455,78.365),
          "kukatpally": (17.478,78.385,17.515,78.425)}
POLLUTANTS = {"CO2":"getCO2Emission","NOx":"getNOxEmission","CO":"getCOEmission","PMx":"getPMxEmission"}

def binary(name):
    candidates = [shutil.which(name)]
    for root in [os.getenv("SUMO_HOME"), str(Path(__import__("sys").prefix)/"Lib/site-packages/sumo"),str(Path(__import__("sys").prefix)/"Scripts")]:
        if root:
            candidates.extend([Path(root)/"bin"/(name+(".exe" if os.name=="nt" else "")),Path(root)/(name+(".exe" if os.name=="nt" else ""))])
    for p in candidates:
        if p and Path(p).is_file(): return str(p)
    raise RuntimeError(f"{name} not found; install SUMO and set SUMO_HOME/PATH")

def shape(s): return [[float(x) for x in p.split(",")[:2]] for p in s.split()]
def passenger(lane):
    return ("passenger" in lane.get("allow","passenger").split() or "all" in lane.get("allow","").split()) and not ({"passenger","all"} & set(lane.get("disallow","").split()))

def topology(path):
    root=ET.parse(path).getroot(); edges={}; lanes={}; programs={}
    for e in root.findall("edge"):
        if e.get("function") in ("internal","crossing","walkingarea") or e.get("id","").startswith(":"): continue
        for l in e.findall("lane"):
            lanes[l.attrib["id"]]={"edge":e.attrib["id"],"length":float(l.get("length",0)),"shape":shape(l.get("shape","")),"passenger":passenger(l)}
        ls=[lanes[l.attrib["id"]] for l in e.findall("lane")]
        if ls: edges[e.attrib["id"]]={"lanes":ls,"length":max(l["length"] for l in ls),"shape":ls[0]["shape"]}
    adj={e:set() for e in edges}
    for c in root.findall("connection"):
        a,b=c.get("from"),c.get("to")
        if a in edges and b in edges:
            la=lanes.get(f"{a}_{c.get('fromLane')}"); lb=lanes.get(f"{b}_{c.get('toLane')}")
            if la and lb and la["passenger"] and lb["passenger"]: adj[a].add(b)
    for p in root.findall("tlLogic"):
        phases=[{"state":x.attrib["state"],"duration":float(x.attrib["duration"]),"next":x.get("next","")} for x in p.findall("phase")]
        programs.setdefault(p.attrib["id"],{})[p.attrib["programID"]]={"type":p.get("type","static"),"phases":phases}
    pts=[p for e in edges.values() for p in e["shape"]]
    if not pts: raise ValueError("Network has no external road geometry")
    bounds=[min(x[0] for x in pts),min(x[1] for x in pts),max(x[0] for x in pts),max(x[1] for x in pts)]
    return {"edges":edges,"lanes":lanes,"adj":{k:sorted(v) for k,v in adj.items()},"programs":programs,"bounds":bounds}

def import_osm(osm, output, pilot):
    if pilot not in PILOTS: raise ValueError("Unknown pilot")
    osm=Path(osm).resolve(); output=Path(output).resolve()
    if not osm.is_file(): raise FileNotFoundError(osm)
    if output.exists() and any(output.iterdir()): raise ValueError("Use an empty output directory")
    output.mkdir(parents=True,exist_ok=True)
    net=output/"network.net.xml"
    subprocess.run([binary("netconvert"),"--osm-files",str(osm),"--output-file",str(net),"--lefthand","true"],check=True)
    t=topology(net)
    manifest={"pilot":pilot,"suggested_bbox_south_west_north_east":PILOTS[pilot],"source":"user-provided OpenStreetMap extract","osm_sha256":hashlib.sha256(osm.read_bytes()).hexdigest(),"network_sha256":hashlib.sha256(net.read_bytes()).hexdigest(),"edges":len(t["edges"]),"signals":len(t["programs"]),"calibrated":False,"attribution":"© OpenStreetMap contributors, ODbL"}
    (output/"metadata.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def shortest(t,a,b):
    q=[(0,a,[])]; seen=set()
    while q:
        cost,k,route=heapq.heappop(q)
        if k in seen: continue
        seen.add(k); route=route+[k]
        if k==b: return route
        for nxt in t["adj"][k]:
            if nxt not in seen: heapq.heappush(q,(cost+t["edges"][nxt]["length"],nxt,route))
    return None

def generate_routes(net, dest, count, duration, seed, emergency=0, emergency_kind="ambulance"):
    if not 0<=emergency<=count<=10000 or duration<1 or emergency_kind not in ("ambulance","fire"): raise ValueError("Invalid route configuration")
    t=topology(net); r=random.Random(seed); edges=[e for e,v in t["edges"].items() if any(l["passenger"] for l in v["lanes"])]
    if len(edges)<2: raise ValueError("Need two passenger-accessible edges")
    root=ET.Element("routes")
    ET.SubElement(root,"vType",id="car",vClass="passenger")
    ET.SubElement(root,"vType",id="emergency",vClass="emergency",guiShape="emergency")
    for i in range(count):
        for _ in range(100):
            a,b=r.sample(edges,2); route=shortest(t,a,b)
            if route: break
        else: raise ValueError("No connected route found")
        v=ET.SubElement(root,"vehicle",id=("emergency_"+("fire_" if emergency_kind=="fire" else "") if i<emergency else "car_")+str(i),type="emergency" if i<emergency else "car",depart=str(round(i*duration/max(count,1),2)))
        ET.SubElement(v,"route",edges=" ".join(route))
    ET.ElementTree(root).write(dest,encoding="utf-8",xml_declaration=True)

@dataclass(frozen=True)
class Weather:
    wind_speed: float=0.; wind_direction: float=0.; temperature: float|None=None
    humidity: float|None=None; mixing_height: float=100.; stability: str="unspecified"
    source: str="offline assumptions (not observations)"; observation_time: str|None=None
    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.wind_speed,self.wind_direction,self.mixing_height)) or self.wind_speed<0 or not 0<=self.wind_direction<=360 or self.mixing_height<=0: raise ValueError("Invalid weather")
        if self.humidity is not None and not 0<=self.humidity<=100: raise ValueError("Invalid humidity")
        if self.temperature is not None and not math.isfinite(self.temperature): raise ValueError("Invalid temperature")
    @property
    def uv(self):
        a=math.radians(self.wind_direction); return (-self.wind_speed*math.sin(a),-self.wind_speed*math.cos(a))

def weather(pilot, cache=None, online=False, fallback=None):
    fallback=fallback or Weather()
    if not online: return fallback
    s,w,n,e=PILOTS[pilot]
    try:
        url="https://api.open-meteo.com/v1/forecast?"+urlencode({"latitude":(s+n)/2,"longitude":(w+e)/2,"current":"temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m","wind_speed_unit":"ms","timezone":"UTC"})
        with urlopen(url,timeout=8) as response: c=json.load(response)["current"]
        out=Weather(c["wind_speed_10m"],c["wind_direction_10m"],c["temperature_2m"],c["relative_humidity_2m"],fallback.mixing_height,fallback.stability,"Open-Meteo current model; mixing height/stability assumed",c["time"])
        if cache: Path(cache).write_text(json.dumps(asdict(out)),encoding="utf-8")
        return out
    except (OSError,ValueError,KeyError,TypeError):
        if cache:
            try:
                d=json.loads(Path(cache).read_text()); d["source"]="cached weather (may be stale); mixing height assumed"; return Weather(**d)
            except (OSError,ValueError,TypeError): pass
        return fallback

def green(state): return any(c in "Gg" for c in state) and not any(c in "yYuU" for c in state)
def phase_mask(program, idx, elapsed, min_green=10, max_green=45):
    """Actions: retain native schedule, extend, request native successor. No phase jumps."""
    phases=program.get("phases",[])
    if program.get("type")!="static" or not 0<=idx<len(phases) or len(phases)<2: return [True,False,False]
    if any(p["next"] or len(p["state"])!=len(phases[0]["state"]) for p in phases): return [True,False,False]
    cur=phases[idx]; nxt=phases[(idx+1)%len(phases)]
    if not green(cur["state"]) or green(nxt["state"]) or nxt["duration"]<3: return [True,False,False]
    # Every service ending in this transition must clear via yellow, not immediately switch to red.
    if not all(b in "GgyY" for a,b in zip(cur["state"],nxt["state"]) if a in "Gg"): return [True,False,False]
    if any(a not in "Gg" and b in "Gg" for a,b in zip(cur["state"],nxt["state"])): return [True,False,False]
    return [True,elapsed+1<max_green,elapsed>=min_green]

class Pollution:
    """Cell box model, concentration excess mg/m³; not a validated AQ forecast."""
    def __init__(self,bounds,weather,size=32):
        self.bounds=bounds; self.weather=weather; self.size=size
        self.dx=max((bounds[2]-bounds[0])/size,1.); self.dy=max((bounds[3]-bounds[1])/size,1.)
        self.mass={k:np.zeros((size,size)) for k in POLLUTANTS}; self.total={k:0. for k in POLLUTANTS}
    def step(self, emissions, dt=1.):
        u,v=self.weather.uv
        for k,m in self.mass.items():
            # Fractional upwind transport substeps, absorbing boundary, simple dilution.
            sub=max(1,math.ceil((abs(u)/self.dx+abs(v)/self.dy)*dt)); fx=abs(u)*dt/self.dx/sub; fy=abs(v)*dt/self.dy/sub
            for _ in range(sub):
                x=np.roll(m,1 if u>=0 else -1,axis=1); x[:,0 if u>=0 else -1]=0
                y=np.roll(m,1 if v>=0 else -1,axis=0); y[0 if v>=0 else -1,:]=0
                m[:]=np.maximum(0,m*max(0,1-fx-fy)+x*fx+y*fy)*math.exp(-dt/sub/300)
            for px,py,rates in emissions:
                rate=rates.get(k)
                if rate is None or not math.isfinite(rate) or rate<0: continue
                self.total[k]+=rate*dt/1e6
                ix=max(0,min(self.size-1,int((px-self.bounds[0])/self.dx))); iy=max(0,min(self.size-1,int((py-self.bounds[1])/self.dy)))
                m[iy,ix]+=rate*dt
    def grids(self): return {k:(m/(self.dx*self.dy*self.weather.mixing_height)).round(6).tolist() for k,m in self.mass.items()}

def simulate(net,routes,pilot="hitec-city",duration=300,controller="fixed",weather_data=None,incidents=(),seed=91001,step=1,cancel=lambda:False):
    import traci
    if controller not in ("fixed","adaptive"): raise ValueError("Unknown real-network controller")
    net=Path(net).resolve(); routes=Path(routes).resolve(); t=topology(net)
    w=weather_data or Weather(); pollution=Pollution(t["bounds"],w)
    for item in incidents:
        if item["lane"] not in t["lanes"] or not 0<=item["start"]<item["end"]<=duration: raise ValueError("Invalid incident lane/time")
    active={}; counts={}; ages={}; completed=0; departed=0; stopped_seconds=0; missing={k:0 for k in POLLUTANTS}
    label=f"real-{os.getpid()}-{time.time_ns()}"
    traci.start([binary("sumo"),"-n",str(net),"-r",str(routes),"--seed",str(seed),"--step-length","1","--no-step-log","true","--time-to-teleport","-1"],label=label)
    c=traci.getConnection(label)
    try:
        for sec in range(duration):
            if cancel(): break
            desired={i["lane"] for i in incidents if i["start"]<=sec<i["end"]}
            for lane in set(active)-desired:
                allowed,disallowed=active.pop(lane)
                if allowed: c.lane.setAllowed(lane,allowed)
                else: c.lane.setDisallowed(lane,disallowed)
            for lane in desired-set(active):
                active[lane]=(c.lane.getAllowed(lane),c.lane.getDisallowed(lane)); c.lane.setDisallowed(lane,["passenger","private","taxi","bus","truck","delivery","motorcycle","emergency"])
            c.simulationStep(); now=sec+1; completed+=c.simulation.getArrivedNumber(); departed+=c.simulation.getDepartedNumber()
            vehicles=[]; emissions=[]; decisions=[]; stopped=0
            for vid in c.vehicle.getIDList():
                x,y=c.vehicle.getPosition(vid); speed=c.vehicle.getSpeed(vid); cls=c.vehicle.getVehicleClass(vid); stopped+=speed<0.1
                rates={}
                for k,method in POLLUTANTS.items():
                    try:
                        val=getattr(c.vehicle,method)(vid)
                        if not math.isfinite(val) or val<0: raise ValueError("invalid emission")
                        rates[k]=val
                    except (AttributeError,ValueError,traci.TraCIException): missing[k]+=1
                emissions.append((x,y,rates)); vehicles.append({"id":vid,"x":x,"y":y,"speed":speed,"class":cls})
            stopped_seconds+=stopped
            pollution.step(emissions)
            nodes=[]
            for jid in c.trafficlight.getIDList():
                idx=c.trafficlight.getPhase(jid); prog=c.trafficlight.getProgram(jid); state=c.trafficlight.getRedYellowGreenState(jid); key=(prog,idx)
                prev,age=ages.get(jid,(None,0)); age=age+1 if prev==key else 0; ages[jid]=(key,age)
                p=t["programs"].get(jid,{}).get(prog,{}); mask=phase_mask(p,idx,age)
                action=0; reason="Native signal program"; queues=[]; emergency_green=False; emergency_red=False
                links=c.trafficlight.getControlledLinks(jid)
                for i,group in enumerate(links):
                    ls={link[0] for link in group}; queued=sum(c.lane.getLastStepHaltingNumber(l) for l in ls); queues.append(queued)
                    emergency=any(c.vehicle.getVehicleClass(v)=="emergency" for l in ls for v in c.lane.getLastStepVehicleIDs(l))
                    if emergency and i<len(state):
                        if state[i] in "Gg": emergency_green=True
                        else: emergency_red=True
                if controller=="adaptive":
                    remaining=c.trafficlight.getNextSwitch(jid)-c.simulation.getTime()
                    green_q=sum(q for i,q in enumerate(queues) if i<len(state) and state[i] in "Gg")
                    red_q=sum(q for i,q in enumerate(queues) if i<len(state) and state[i] not in "Gg")
                    # Maximum applies only to controller-induced extensions; native phases untouched.
                    if mask[2] and (emergency_red and not emergency_green or (not emergency_green and red_q>green_q+2)):
                        c.trafficlight.setPhaseDuration(jid,min(max(remaining,0.1),1.)); action=2; reason="Request programmed clearance: emergency/red queue"
                    elif mask[1] and remaining<2 and (emergency_green or green_q>red_q+2):
                        c.trafficlight.setPhaseDuration(jid,min(3.,45-age)); action=1; reason="Extend legal green: emergency/green queue"
                decisions.append({"junction":jid,"phase":idx,"mask":mask,"action":action,"reason":reason,"age":age,"queues":queues})
                nodes.append({"id":jid,"phase":state,"queues":queues})
            if now%step==0 or now==duration:
                grids=pollution.grids()
                yield {"time":now,"metrics":{"completed":completed,"departed":departed,"active":len(vehicles),"queue":stopped,"stopped_vehicle_seconds":stopped_seconds,"kg":pollution.total["CO2"],"pollutant_kg":dict(pollution.total),"missing_emission_samples":dict(missing)},"cars":vehicles,"nodes":nodes,"decisions":decisions,"grid":grids["CO2"],"pollution":grids,"weather":asdict(w),"bounds":t["bounds"],"active_incidents":[i for i in incidents if i["lane"] in active and i["start"]<=sec<i["end"]],"network":str(net.name),"calibrated":False}
    finally: c.close()
