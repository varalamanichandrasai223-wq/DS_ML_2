# Sumo Simulation Guide

From the root run python -m src.city, then sumo -c simulation/demo/city.sumocfg. Use sumo-gui -c simulation/demo/city.sumocfg on a graphical machine. This standalone demonstration uses the network’s native signal plan. Use the runner to reproduce the controlled benchmark.

The grid has 120 m links with fringe entries. The reference XML lives in simulation/city.net.xml. Rebuild with netgenerate --grid --grid.number 2 --grid.length 120 --grid.attach-length 120 --tls.guess --tls.guess.threshold 0 --no-turnarounds -o simulation/city.net.xml. Larger grids are generated on demand. The incoming lane order is north, east, south, west. Recheck it before importing new roads.

City.tick applies decisions at 10-second boundaries, including a 3-second amber transition. The first interval holds north–south. A changed request must allow at least seven green seconds and a timer forces reversal at the first decision with age ≥37 seconds. The initial phase can last 40 s. These are simulated rules only.
