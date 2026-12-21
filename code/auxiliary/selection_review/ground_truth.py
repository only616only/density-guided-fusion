"""Read only reference PLY files for scoring, never used in candidate selection."""
import json,tarfile,hashlib
from pathlib import Path
from prepare import ROOT,TMP,KEYS
def extract():
    dest=TMP/'gt'
    dest.mkdir(parents=True,exist_ok=True)
    base=ROOT/'实验代码备份/当前论文复现_20261023/server_archives'
    archive=base/'08_baseline_inputs_results.tar.gz'
    info=json.loads((base/'08_baseline_inputs_results.verified.json').read_text())
    sha=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):sha.update(chunk)
    assert sha.hexdigest() in json.dumps(info)
    hashes={}
    with tarfile.open(archive,'r|gz') as f:
        for m in f:
            if not m.isfile() or not m.name.endswith('_GT.ply'):continue
            if 'paper_artifacts/compc_official_synthetic_reproduced_10objects_v1/objects/' in m.name:
                key='synthetic_'+Path(m.name).parent.name
            elif 'paper_artifacts/genpc_current_official_redwood_10scenes_v1/pointclouds/' in m.name:
                key='redwood_'+Path(m.name).name.split('_')[0]
            else:continue
            if key not in KEYS:continue
            assert key not in hashes
            raw=f.extractfile(m).read()
            hashes[key]=hashlib.sha256(raw).hexdigest()
            (dest/(key+'.ply')).write_bytes(raw)
    assert set(hashes)==set(KEYS)
    (dest/'sha256.json').write_text(json.dumps(hashes,indent=2))
    print('References',len(hashes))
if __name__=='__main__':extract()
