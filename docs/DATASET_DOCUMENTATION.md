# Dataset Documentation

All demand is synthetic. Run python -m src.city and python scripts/check_data.py. The demo uses independent per-entry Bernoulli draws with probability demand/3600 each second. Seed 1 produced 264 scheduled vehicles including 36 trucks on eight routes. Vehicles travel straight across the grid. Blocking west entry 0 suppresses its arrivals and does not reroute them.

Validate route IDs, departure range, vehicle class and duplicates before training. Reject invalid rows instead of imputing physical quantities. Review reports/eda.csv for outliers, especially peak concentration. Large values remain in the experiment. Training RNG seeds 7–256 select separate traffic seeds below 90000. Final evaluation uses 92001–92005. Pilot results use 91001–91003.

Optional future sources include [OpenStreetMap extracts](https://download.geofabrik.de/) under ODbL with attribution and [NASA POWER](https://power.larc.nasa.gov/) for weather. Check provider terms, location, time alignment and units before import. Neither source supplied these results.
