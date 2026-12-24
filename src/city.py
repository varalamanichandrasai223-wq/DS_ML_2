"""One isolated SUMO instance per process. Coordinates are metres east and north."""

import math, random, tempfile
import os
import sys
from pathlib import Path
import numpy as np
from src.signal_safety import validate_mask, AMBER_SECONDS, SafetyAudit, validate_program
from xml.etree import ElementTree as ET
import hashlib


def generate(folder, n=2, duration=300, demand=400, truck=0.1, seed=1, closure=False,
             demand_profile=None, start_time="08:00", demand_scale=1.0):
    import subprocess, shutil

    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    profile = None
    if demand_profile is not None:
        from src.demand import DemandProfile
        profile = DemandProfile(demand_profile, start_time, demand_scale)
    if n == 2:
        shutil.copyfile(
            Path(__file__).resolve().parents[1] / "simulation/city.net.xml",
            p / "grid.xml",
        )
    else:
        subprocess.run(
            [
                "netgenerate",
                "--grid",
                "--grid.number",
                str(n),
                "--grid.length",
                "120",
                "--grid.attach-length",
                "120",
                "--tls.guess",
                "--tls.guess.threshold",
                "0",
                "--no-turnarounds",
                "-o",
                str(p / "grid.xml"),
            ],
            check=True,
        )
    routes = []
    for i in range(n):
        for a, b, line in [
            ("left", "right", [chr(65 + j) + str(i) for j in range(n)]),
            ("bottom", "top", [chr(65 + i) + str(j) for j in range(n)]),
        ]:
            path = [a + str(i), *line, b + str(i)]
            for pts in [path, path[::-1]]:
                if closure and pts[0] == "left0":
                    continue
                routes.append(" ".join(x + y for x, y in zip(pts, pts[1:])))
    rng = random.Random(seed)
    with (p / "traffic.rou.xml").open("w") as f:
        print(
            '<routes><vType id="car" emissionClass="HBEFA3/PC_G_EU4"/><vType id="heavy" vClass="truck" emissionClass="HBEFA3/HDV_D_EU4"/>',
            file=f,
        )
        for i, r in enumerate(routes):
            print(f'<route id="r{i}" edges="{r}"/>', file=f)
        for t in range(duration):
            for i in range(len(routes)):
                if rng.random() < (profile.rate(t) if profile else demand) / 3600:
                    kind = "heavy" if rng.random() < truck else "car"
                    print(
                        f'<vehicle id="v{t}_{i}" type="{kind}" route="r{i}" depart="{t}"/>',
                        file=f,
                    )
        print("</routes>", file=f)
    (p / "city.sumocfg").write_text(
        f'<configuration><input><net-file value="grid.xml"/><route-files value="traffic.rou.xml"/></input><time><end value="{duration+1}"/></time></configuration>'
    )


def advance(c, source, u, v, k=8, loss=0.002):
    # First order upwind with zero inflow and absorbing diffusive boundaries.
    dx = 20
    rate = (abs(u) + abs(v)) / dx + 4 * k / dx**2 + loss
    steps = max(1, math.ceil(rate / 0.9))
    for _ in range(steps):
        z = np.pad(c, 1)
        c = (
            c
            + (
                source / (dx * dx * 10)
                - rate * c
                + (k / dx**2 + max(u, 0) / dx) * z[1:-1, :-2]
                + (k / dx**2 + max(-u, 0) / dx) * z[1:-1, 2:]
                + (k / dx**2 + max(v, 0) / dx) * z[:-2, 1:-1]
                + (k / dx**2 + max(-v, 0) / dx) * z[2:, 1:-1]
            )
            / steps
        )
    return c


class City:
    def __init__(self, seed=1, n=2, u=2, v=0, live=False, strict_signals=False, **kw):
        backend = os.environ.get("ECOTWIN_SUMO_BACKEND", "auto").strip().lower()
        if backend not in {"auto", "traci", "libsumo"}:
            raise ValueError("ECOTWIN_SUMO_BACKEND must be auto, traci or libsumo")
        if live or backend == "traci" or (backend == "auto" and sys.platform == "win32"):
            # TraCI can otherwise redirect its import to native libraries.
            os.environ.pop("LIBSUMO_AS_TRACI", None)
            os.environ.pop("LIBTRACI_AS_TRACI", None)
            import traci as s
        else:
            import libsumo as s
        self.s = s
        self.tmp = tempfile.TemporaryDirectory()
        generate(self.tmp.name, n=n, seed=seed, **kw)
        route_path = Path(self.tmp.name) / "traffic.rou.xml"
        self.scheduled = len(ET.parse(route_path).getroot().findall("vehicle"))
        self.route_sha256 = hashlib.sha256(route_path.read_bytes()).hexdigest()
        self.departed = 0
        self.stopped_seconds = 0
        self.travel_times = []
        self.signal_audit = SafetyAudit()
        self.strict_signals = strict_signals
        if strict_signals:
            try:
                logics = ET.parse(Path(self.tmp.name) / "grid.xml").getroot().findall("tlLogic")
                if len(logics) != n*n or len({logic.get("id") for logic in logics}) != n*n:
                    raise ValueError("Expected one signal program per synthetic junction")
                for logic in logics:
                    validate_program([p.attrib["state"] for p in logic.findall("phase")])
            except Exception:
                self.tmp.cleanup()
                raise
        s.start(
            [
                "sumo",
                "-c",
                self.tmp.name + "/city.sumocfg",
                "--seed",
                str(seed),
                "--no-step-log",
                "--no-warnings",
            ]
        )
        self.ids = sorted(s.trafficlight.getIDList())
        self.positions = [s.junction.getPosition(j) for j in self.ids]
        self.roads = [
            [x[:-2] for x in dict.fromkeys(s.trafficlight.getControlledLanes(j))]
            for j in self.ids
        ]
        self.green = [0] * len(self.ids)
        self.age = self.green.copy()
        self.q = np.zeros((len(self.ids), 2))
        self.pressure = self.q.copy()
        self.c = np.zeros(((n + 1) * 6,) * 2)
        self.u, self.v = u, v
        self.t = self.total = self.arrived = self.travel = self.wait = self.rate = (
            self.last
        ) = 0
        self.cars = []
        self.entry = {}

    def tick(self, a):
        s = self.s
        if self.t % 10 == 0:
            a = validate_mask(a, len(self.ids))
            self.last = a
            for i, j in enumerate(self.ids):
                target = self.signal_audit.decide((a >> i) & 1, self.green[i], self.age[i])
                if target != self.green[i]:
                    s.trafficlight.setPhase(j, 2 * self.green[i] + 1)
                    if self.strict_signals:
                        s.trafficlight.setPhaseDuration(j, 100000)
                    self.green[i] = target
                    self.age[i] = -AMBER_SECONDS
        for i, j in enumerate(self.ids):
            if self.age[i] == 0:
                s.trafficlight.setPhase(j, 2 * self.green[i])
                s.trafficlight.setPhaseDuration(j, 100000)
            if self.age[i] < 0:
                self.signal_audit.amber_ticks += 1
            if self.strict_signals:
                expected = 2 * self.green[i] if self.age[i] >= 0 else 2 * (1-self.green[i]) + 1
                if s.trafficlight.getPhase(j) != expected:
                    raise RuntimeError(f"Unexpected traffic signal phase at {j}")
            self.age[i] += 1
        s.simulationStep()
        self.t += 1
        for x in s.simulation.getDepartedIDList():
            self.departed += 1
            self.entry[x] = self.t
        for x in s.simulation.getArrivedIDList():
            self.arrived += 1
            elapsed = self.t - self.entry.pop(x, self.t)
            self.travel += elapsed
            self.travel_times.append(elapsed)
        src = np.zeros_like(self.c)
        self.cars = []
        self.wait = 0
        for name in s.vehicle.getIDList():
            x, y = s.vehicle.getPosition(name)
            e = max(0.0, s.vehicle.getCO2Emission(name))
            src[int(y // 20), int(x // 20)] += e
            speed = s.vehicle.getSpeed(name)
            self.stopped_seconds += int(speed < 0.1)
            self.cars.append(
                [
                    round(x, 2),
                    round(y, 2),
                    round(e, 1),
                    round(speed, 2),
                ]
            )
            self.wait += s.vehicle.getWaitingTime(name)
        self.wait /= max(1, len(self.cars))
        self.rate = float(src.sum())
        self.total += self.rate / 1e6
        self.c = advance(self.c, src, self.u, self.v)
        for i, edges in enumerate(self.roads):
            self.q[i] = 0
            self.pressure[i] = 0
            for m, edge in enumerate(edges):
                val = s.edge.getLastStepHaltingNumber(edge)
                self.q[i, m % 2] += val
                j = self.ids[i]
                out = j + edges[(m + 2) % 4][: -len(j)]
                self.pressure[i, m % 2] += val - s.edge.getLastStepHaltingNumber(out)

    def close(self):
        try:
            self.s.close()
        finally:
            self.tmp.cleanup()


if __name__ == "__main__":
    generate("simulation/demo")
