"""Run browser checks on a separate ephemeral port and temporary database."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os, socket, subprocess, sys, time
from urllib.request import urlopen

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            port=sock.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        env=dict(os.environ,ECOTWIN_DB=str(Path(tmp)/'browser.sqlite'),ECOTWIN_URL=url)
        server=subprocess.Popen([sys.executable,'-m','uvicorn','backend.main:app',
                                 '--host','127.0.0.1','--port',str(port)],env=env)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError('Server failed to start')
                try:
                    with urlopen(url+'/api/v1/health',timeout=1) as r:
                        if r.status==200: break
                except OSError:
                    time.sleep(.25)
            else: raise TimeoutError('Server did not become ready')
            subprocess.run([sys.executable,'tests/browser.py'],env=env,check=True,timeout=240)
        finally:
            server.terminate()
            server.wait(timeout=20)
