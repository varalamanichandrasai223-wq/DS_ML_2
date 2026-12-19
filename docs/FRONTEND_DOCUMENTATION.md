# Frontend Documentation

The React entry frontend/src/main.tsx holds settings, connection status and up to 300 plot samples. Leaflet uses a local Cartesian CRS. Position [x,y] becomes [y,x]. Every update clears the dynamic layer and draws concentration, vehicles and junction labels. The static roads remain in place. The browser retries a lost connection after 1.8 seconds.

Run npm ci and npm run dev inside frontend while the backend runs. Vite proxies API requests and WebSockets to 127.0.0.1:8000. Run npm run build to replace dist. Benchmark data is the recorded experiment, independent of the current dashboard run. The Training tab reads stored returns. Full memory profiling remains pending.
