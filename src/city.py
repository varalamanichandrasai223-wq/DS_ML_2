
"""One isolated SUMO instance per process.
Coordinates are metres east and north.
Supports constant and SCATS-informed dynamic traffic demand.
"""

import math
import random
import tempfile
from pathlib import Path

import numpy as np


def generate(
    folder,
    n=2,
    duration=300,
    demand=400,
    truck=0.1,
    seed=1,
    closure=False,
    demand_profile=None,
    start_time="08:00",
    demand_scale=1.0
):
    import subprocess
    import shutil

    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------
    # 1. Generate road network
    # ---------------------------------------------

    if n == 2:
        shutil.copyfile(
            Path(__file__).resolve().parents[1]
            / "simulation/city.net.xml",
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

    # ---------------------------------------------
    # 2. Generate vehicle routes
    # ---------------------------------------------

    routes = []

    for i in range(n):

        for a, b, line in [
            (
                "left",
                "right",
                [chr(65 + j) + str(i) for j in range(n)]
            ),
            (
                "bottom",
                "top",
                [chr(65 + i) + str(j) for j in range(n)]
            ),
        ]:

            path = [a + str(i), *line, b + str(i)]

            for pts in [path, path[::-1]]:

                if closure and pts[0] == "left0":
                    continue

                routes.append(
                    " ".join(
                        x + y
                        for x, y in zip(pts, pts[1:])
                    )
                )

    # ---------------------------------------------
    # 3. Initialize dynamic demand profile
    # ---------------------------------------------

    profile = None

    if demand_profile is not None:

        from src.demand import DemandProfile

        profile = DemandProfile(
            scenario=demand_profile,
            start_time=start_time,
            scale=demand_scale
        )

    # Reproducible random vehicle generation
    rng = random.Random(seed)

    # ---------------------------------------------
    # 4. Generate vehicles
    # ---------------------------------------------

    with (p / "traffic.rou.xml").open("w") as f:

        print(
            '<routes>'
            '<vType id="car" '
            'emissionClass="HBEFA3/PC_G_EU4"/>'
            '<vType id="heavy" vClass="truck" '
            'emissionClass="HBEFA3/HDV_D_EU4"/>',
            file=f,
        )

        for i, r in enumerate(routes):

            print(
                f'<route id="r{i}" edges="{r}"/>',
                file=f
            )

        for t in range(duration):

            # Dynamic demand changes every 15 minutes.
            # Original constant demand remains the default.
            current_demand = (
                profile.rate(t)
                if profile is not None
                else demand
            )

            for i in range(len(routes)):

                if rng.random() < current_demand / 3600:

                    kind = (
                        "heavy"
                        if rng.random() < truck
                        else "car"
                    )

                    print(
                        f'<vehicle id="v{t}_{i}" '
                        f'type="{kind}" '
                        f'route="r{i}" '
                        f'depart="{t}"/>',
                        file=f,
                    )

        print("</routes>", file=f)

    # ---------------------------------------------
    # 5. Generate SUMO configuration
    # ---------------------------------------------

    (p / "city.sumocfg").write_text(
        f'<configuration>'
        f'<input>'
        f'<net-file value="grid.xml"/>'
        f'<route-files value="traffic.rou.xml"/>'
        f'</input>'
        f'<time>'
        f'<end value="{duration + 1}"/>'
        f'</time>'
        f'</configuration>'
    )


# =================================================
# CO2 DISPERSION MODEL
# =================================================

def advance(c, source, u, v, k=8, loss=0.002):

    # First order upwind with zero inflow
    # and absorbing diffusive boundaries.

    dx = 20

    rate = (
        (abs(u) + abs(v)) / dx
        + 4 * k / dx**2
        + loss
    )

    steps = max(1, math.ceil(rate / 0.9))

    for _ in range(steps):

        z = np.pad(c, 1)

        c = (
            c
            + (
                source / (dx * dx * 10)
                - rate * c
                + (
                    k / dx**2
                    + max(u, 0) / dx
                ) * z[1:-1, :-2]
                + (
                    k / dx**2
                    + max(-u, 0) / dx
                ) * z[1:-1, 2:]
                + (
                    k / dx**2
                    + max(v, 0) / dx
                ) * z[:-2, 1:-1]
                + (
                    k / dx**2
                    + max(-v, 0) / dx
                ) * z[2:, 1:-1]
            )
            / steps
        )

    return c


# =================================================
# SUMO CITY SIMULATION
# =================================================

class City:

    def __init__(
        self,
        seed=1,
        n=2,
        u=2,
        v=0,
        live=False,
        **kw
    ):

        if live:
            import traci as s
        else:
            import libsumo as s

        self.s = s

        self.tmp = tempfile.TemporaryDirectory()

        generate(
            self.tmp.name,
            n=n,
            seed=seed,
            **kw
        )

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

        self.ids = sorted(
            s.trafficlight.getIDList()
        )

        self.positions = [
            s.junction.getPosition(j)
            for j in self.ids
        ]

        self.roads = [
            [
                x[:-2]
                for x in dict.fromkeys(
                    s.trafficlight.getControlledLanes(j)
                )
            ]
            for j in self.ids
        ]

        self.green = [0] * len(self.ids)

        self.age = self.green.copy()

        self.q = np.zeros(
            (len(self.ids), 2)
        )

        self.pressure = self.q.copy()

        self.c = np.zeros(
            ((n + 1) * 6,) * 2
        )

        self.u, self.v = u, v

        self.t = self.total = self.arrived = (
            self.travel
        ) = self.wait = self.rate = self.last = 0

        self.cars = []

        self.entry = {}

    # ---------------------------------------------
    # Simulation step
    # ---------------------------------------------

    def tick(self, a):

        s = self.s

        # Traffic signal control

        if self.t % 10 == 0:

            self.last = a

            for i, j in enumerate(self.ids):

                target = (a >> i) & 1

                if self.age[i] >= 37:
                    target = 1 - self.green[i]

                if (
                    target != self.green[i]
                    and self.age[i] >= 7
                ):

                    s.trafficlight.setPhase(
                        j,
                        2 * self.green[i] + 1
                    )

                    self.green[i] = target

                    self.age[i] = -3

        for i, j in enumerate(self.ids):

            if self.age[i] == 0:

                s.trafficlight.setPhase(
                    j,
                    2 * self.green[i]
                )

                s.trafficlight.setPhaseDuration(
                    j,
                    100000
                )

            self.age[i] += 1

        # Advance SUMO by one second

        s.simulationStep()

        self.t += 1

        # Vehicle departure tracking

        for x in s.simulation.getDepartedIDList():

            self.entry[x] = self.t

        # Vehicle arrival and travel-time tracking

        for x in s.simulation.getArrivedIDList():

            self.arrived += 1

            self.travel += (
                self.t
                - self.entry.pop(x, self.t)
            )

        # CO2 source grid

        src = np.zeros_like(self.c)

        self.cars = []

        self.wait = 0

        for name in s.vehicle.getIDList():

            x, y = s.vehicle.getPosition(name)

            e = max(
                0.0,
                s.vehicle.getCO2Emission(name)
            )

            src[
                int(y // 20),
                int(x // 20)
            ] += e

            self.cars.append(
                [
                    round(x, 2),
                    round(y, 2),
                    round(e, 1),
                    round(
                        s.vehicle.getSpeed(name),
                        2
                    ),
                ]
            )

            self.wait += (
                s.vehicle.getWaitingTime(name)
            )

        # Average waiting time

        self.wait /= max(
            1,
            len(self.cars)
        )

        # CO2 emission rate in mg/s

        self.rate = float(src.sum())

        # Accumulated CO2 emissions in kilograms

        self.total += self.rate / 1e6

        # Wind-based CO2 dispersion

        self.c = advance(
            self.c,
            src,
            self.u,
            self.v
        )

        # Queue and pressure calculation

        for i, edges in enumerate(self.roads):

            self.q[i] = 0

            self.pressure[i] = 0

            for m, edge in enumerate(edges):

                val = (
                    s.edge.getLastStepHaltingNumber(edge)
                )

                self.q[i, m % 2] += val

                j = self.ids[i]

                out = (
                    j
                    + edges[(m + 2) % 4][: -len(j)]
                )

                self.pressure[i, m % 2] += (
                    val
                    - s.edge.getLastStepHaltingNumber(out)
                )

    # ---------------------------------------------
    # Close simulation
    # ---------------------------------------------

    def close(self):

        try:
            self.s.close()

        finally:
            self.tmp.cleanup()
            
if __name__ == "__main__":

    generate("simulation/demo")
