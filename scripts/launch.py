"""Open the local dashboard once the service is ready."""
import socket
import threading
import time
import webbrowser
from urllib.request import urlopen
from pathlib import Path
import uvicorn

def open_browser(url):
    for _ in range(100):
        try:
            with urlopen(url + "api/v1/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(.25)

if __name__ == "__main__":
    if not Path("frontend/dist/index.html").is_file():
        raise SystemExit("Missing dashboard. Extract the whole ZIP before running.")
    with socket.socket() as sock:
        for port in range(8000,8011):
            try:
                sock.bind(("127.0.0.1",port))
                break
            except OSError:
                continue
        else:
            raise SystemExit("Local ports 8000-8010 are in use.")
        url = f"http://127.0.0.1:{port}/"
        print("EcoTwin dashboard",url,"  Press Ctrl+C to stop.",flush=True)
        threading.Thread(target=open_browser, args=(url,), daemon=True).start()
        uvicorn.Server(uvicorn.Config("backend.main:app",host="127.0.0.1",port=port)).run(sockets=[sock])
