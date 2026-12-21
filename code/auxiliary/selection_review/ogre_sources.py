"""Verify the new Ogre export using local records before reading the registered coordinates."""
from pathlib import Path
import tarfile,hashlib,gzip,sys,json,shutil,os,zipfile
import numpy as np
from consensus_guided_fusion import sha256
ROOT=Path(os.environ.get("CLOUD_ROOT",Path(__file__).resolve().parents[3]))
TMP=Path(os.environ.get("CLOUD_WORK",ROOT/'tmp/pdfs/无卡复核_20261214'))
SCENE=TMP/'ogre'
REPORT=ROOT/'output/consensus_ablation_20261211/ogre_report.json'
SUMMARY=ROOT/'output/consensus_tuning_20261211/ogre_tuned/summary.json'
def verify(source):
    report=json.loads(REPORT.read_text())['fusion']
    known={('source.npz' if role=='source' else 'ref_'+role+'.npz'):v for role,v in report['aligned_sha256'].items()}
    known['spatial_models.npz']=report['baseline_gmm_sha256']
    known['ogre.ply']=report['raw_scan_sha256']
    expected=set(known)|{'gate_fields.npz','SHA256SUMS'}
    with gzip.open(source,'rb') as f:
        while f.read(1<<20):pass
    with tarfile.open(source,mode='r:gz') as f:
        assert set(f.getnames())==expected and len(f.getnames())==len(expected)
        assert all(m.isfile() and 0<m.size<80*1024**2 for m in f)
        checksum=f.extractfile('SHA256SUMS').read().decode('ascii')
        sums={s.split()[1]:s.split()[0] for s in checksum.splitlines()}
        assert set(sums)==expected-{'SHA256SUMS'}
        assert all(known[s]==sums[s] for s in known)
        checked={}
        for filename,digest in sums.items():
            body=f.extractfile(filename).read()
            assert hashlib.sha256(body).hexdigest()==digest
            checked[filename]=body
    SCENE.mkdir(exist_ok=True,parents=True)
    for filename,body in checked.items():
        dest=SCENE/filename
        if not dest.exists():dest.write_bytes(body)
        assert sha256(dest)==sums[filename]
        if dest.suffix=='.npz':
            with zipfile.ZipFile(dest) as f:assert f.testzip() is None
    (SCENE/'SHA256SUMS').write_text(checksum)
    gt=ROOT/'tmp/pdfs/筛选优化预实验_20261214/gt/ogre.ply'
    assert sha256(gt)==json.loads(SUMMARY.read_text())['input_hashes']['gt_sha256']
    (TMP/'gt').mkdir(exist_ok=True)
    shutil.copyfile(gt,TMP/'gt/synthetic_ogre.ply')
    print('OGRE_FILES_VERIFIED',len(sums),sha256(source),flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]))
