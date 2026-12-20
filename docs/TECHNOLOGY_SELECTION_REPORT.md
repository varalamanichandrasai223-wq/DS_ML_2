# Technology Selection Report

|Choice and location|Alternative and reason|Cost or boundary|
|---|---|---|
|SUMO 1.29 in City|CityFlow would require a different interface and emissions integration. SUMO supplies vehicle rates.|Synthetic routes only. TraCI adds round trips.|
|Gymnasium 1.0 and Ray RLlib 2.48|Stable-Baselines3 offers a simpler trainer. RLlib fits the assignment and exposes both torch policies.|Pinned legacy policy API. Review compatibility before upgrading.|
|PyTorch CPU 2.7.1|TensorFlow would duplicate the existing policy stack.|Small batches suit CPU. No GPU benchmark.|
|FastAPI and Pydantic|Flask needs added validation and socket integration. Django offers accounts and ORM beyond this local scope.|Use one worker with memory-resident state.|
|WebSockets plus REST|Polling may repeatedly request unchanged state. Push new frames and use REST for commands.|Reconnect may skip frames.|
|React 19 and TypeScript|Streamlit would require a custom component for persistent Leaflet state.|Node required for rebuilding.|
|Leaflet 1.9|Deck.gl offers GPU layers for larger fleets. Leaflet Simple CRS works offline in metres.|Layer rebuilds cost time for larger grids.|
|SQLite|PostgreSQL/PostGIS supports multiple writers and spatial queries.|Only run summaries persist here.|
|Docker|Manual installation is useful for debugging. Packaging standardizes the Linux dependencies.|Image build needs network, storage and validation.|
|Finite volume grid|CFD resolves more flow details but needs geometry and calibration.|No building or turbulence validation.|

NumPy handles the spatial arrays. Pandas groups paired evaluations and SciPy computes t intervals. TensorBoard reads the scalar history. Other direct pins and the JS dependency tree appear in the manifests. See THIRD_PARTY_LICENSES.md.
