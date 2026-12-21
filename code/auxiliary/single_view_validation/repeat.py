"""Recreate and check the frozen-candidate surface reconstruction, without reading references."""
import sys,subprocess,os,hashlib,json,argparse
from pathlib import Path
from time import monotonic
root=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,default=root.parent/'点云质量优化_20261215/inputs')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',default=3,type=int)
    a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    log=dict()
    for phase in ['anchor','final']:
        start=monotonic()
        cmd=[sys.executable,'-B',root/'code'/('rebuild.py' if phase=='anchor' else 'uniform.py'),
             '--out',a.out/phase,'--inputs',a.inputs,'--workers',str(a.workers)]
        if phase=='final':cmd+=['--anchors',a.out/'anchor']
        subprocess.run(cmd,env=env,check=True)
        log[phase+'_seconds']=monotonic()-start
    proofs=[]
    for scene in sorted((root/'clouds').iterdir()):
        if not scene.is_dir():continue
        k=scene.name
        record=json.loads((scene/'record.json').read_text())
        assert sha(a.out/'anchor'/k/'native.ply')==record['anchor_sha256']
        for group in ['clouds','proposals']:
            for name in ['native.ply','eval16384.ply']:
                file=Path(group)/k/name
                digest=sha(a.out/'final'/file)
                assert digest==sha(root/file),str(file)
                proofs.append(dict(file=str(file),sha256=digest))
    assert len(proofs)==72
    log.update(anchor_native=18,exact_matches=len(proofs),matches=proofs)
    (a.out/'repeat.json').write_text(json.dumps(log,ensure_ascii=False,indent=2))
    print('Repeat matches',len(proofs),flush=True)
if __name__=='__main__':main()
