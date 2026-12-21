"""Require continued support for two-ended structures before accepting a new surface.
Uses the anchor and proposal only. The inputs are outputs of rebuild.py and uniform.py.
"""
from pathlib import Path
import json,sys,argparse,shutil
import numpy as np
from scipy.spatial import cKDTree as Tree
from two_view import read,sha,write,fps
from continuity import decide
ROOT=Path(__file__).resolve().parents[1]

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--anchors',type=Path,default=ROOT.parent/'曲面补全验证_20261215/clouds')
    a.add_argument('--candidates',type=Path,default=ROOT/'proposals')
    a.add_argument('--out',type=Path,default=ROOT/'final')
    args=a.parse_args()
    target=args.out/'clouds'
    target.mkdir(parents=True,exist_ok=False)
    protocol=dict(preceding_protocol_sha256=sha(ROOT/'protocol.json'), guard_sha256=sha(Path(__file__)),
        rule='Keep the anchor if any point on its corroborated, doubly attached arches is farther than 1.5 h from the native proposal. Otherwise use the fixed scan-only test.',
        radius_factor=1.5,complete_reference_used_at_selection=False)
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    summary={}
    for p in sorted(args.candidates.glob('*/record.json')):
        meta=json.loads(p.read_text())
        k=meta['key'];anchor=args.anchors/k
        assert k==p.parent.name
        cached=json.loads((anchor/'record.json').read_text())
        assert cached['input_sha256']==meta['input_sha256']
        for folder,record in ((anchor,cached),(p.parent,meta)):
            for f in ('native.ply','origin.npz','eval16384.ply'):
                assert sha(folder/f)==record['sha256'][f]
        assert sha(anchor/'native.ply')==meta['anchor_sha256']
        x0=read(anchor/'native.ply');x1=read(p.parent/'native.ply')
        n=meta['scan'];np.testing.assert_array_equal(x0[:n],x1[:n])
        assert len(x0)==len(x1)==n+32768
        with np.load(anchor/'origin.npz',allow_pickle=False)as z:
            marks=z['native_arch'].astype(bool);h=float(z['h'])
        assert not marks[:n].any() and marks.sum()==cached['arch_native']
        dist=Tree(x1).query(x0[marks])[0]/h if marks.any() else np.empty(0)
        unsupported=int((dist>protocol['radius_factor']).sum())
        passed=decide(meta['anchor'],meta['proposal'])
        assert passed==meta['accept_proposal']
        adopted=bool(passed and not unsupported)
        chosen=p.parent if adopted else anchor
        decision=('proposal' if adopted else 'anchor_bridge' if passed else 'anchor_continuity')
        y=x1 if adopted else x0
        idx=fps(y,16384)
        np.testing.assert_array_equal(y[idx],read(chosen/'eval16384.ply'))
        assert len(np.unique(y[idx],axis=0))==16384
        dest=target/k
        dest.mkdir()
        for f in ['native.ply','eval16384.ply','origin.npz']:shutil.copyfile(chosen/f,dest/f)
        row=dict(arch_native=int(marks.sum()),lost_support_native=unsupported,max_dist_h=float(dist.max()) if len(dist) else None,
            chosen=decision,added_eval=int((idx>=n).sum()),scan_n=n)
        summary[k]=row
        rec=dict(meta,branch=decision,initial_scan_test=bool(passed),accept_proposal=adopted,
            added_eval=row['added_eval'],bridge_preservation=row,final_protocol_sha256=sha(args.out/'protocol.json'),
            sha256={f.name:sha(f)for f in dest.iterdir()})
        (dest/'record.json').write_text(json.dumps(rec,indent=2,allow_nan=False))
        print(k,decision,len(dist),unsupported,flush=True)
    assert len(summary)==18
    (args.out/'decisions.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
