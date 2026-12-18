"""Windows and Linux workstream checks. Run from the extracted project root."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def command(*args):
    print('+ python', *args, flush=True)
    subprocess.run([sys.executable,*args],check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('role', choices=['A','B','C','D','ALL'])
    role=parser.parse_args().role
    tests={'A':'city','B':'env','C':'backend','D':'integration'}
    command('-m','pytest','-q',*(['tests/test_'+tests[role]+'.py'] if role!='ALL' else []))
    if role in ('A','ALL'):
        command('-m','src.city')
        command('-m','scripts.check_data')
        data=json.loads(Path('reports/quality.json').read_text())
        print(data)
        if data['duplicate_ids'] or data['routes']!=8:
            raise ValueError('Review generated routes and IDs')
    if role in ('B','ALL'):
        from src.evaluate import run
        stats={name:list(run(name, duration=100, seed=92001))[0]['metrics']
               for name in ('fixed','ppo','dqn','traffic')}
        Path('reports/team_demo.json').write_text(json.dumps(stats,indent=2))
        for name,metrics in stats.items():
            print(name,round(metrics['kg'],3),'kg,',metrics['completed'],'trips')
    if role in ('C','ALL'):
        command('-m','scripts.parity')
    if role in ('D','ALL'):
        print('Dashboard and export contracts passed. Run start.bat for a live session.')
    print('PASS',role,flush=True)

if __name__=='__main__':
    main()
