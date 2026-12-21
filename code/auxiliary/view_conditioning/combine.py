"""Run the same two-view + conditional reflection experiment on every case, without evaluation data."""
from pathlib import Path
import json,argparse,subprocess,sys,os
from two_view import P,PRE,BASE,trial
def run(t):
    prefix=P/'two_view'
    if not (prefix/t).exists():trial(t,prefix)
    parent=prefix/t/'clouds'
    record,=parent.glob('*/record.json')
    d=json.loads(record.read_text())
    # Fit the symmetry plane to the four hypotheses of the group contributing the anchor.
    src=(P/t if d['anchor_group'] else BASE)/'inputs'/(d['key']+'.npz')
    dest=P/'combined'/t/'clouds'
    env={**os.environ,'PYTHONPATH':str(PRE/'code')+os.pathsep+os.getenv('PYTHONPATH','')}
    subprocess.run([sys.executable,'-B',str(P/'code/symmetric.py'),str(src),str(record.parent/'native.ply'),str(dest)],env=env,check=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='*',default=['cow','max-planck','06830'])
    args=ap.parse_args()
    for t in args.tags:run(t)

