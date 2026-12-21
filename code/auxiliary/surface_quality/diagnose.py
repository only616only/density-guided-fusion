"""Separate absent geometry from coverage lost when selecting points. Evaluation only."""
import csv
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.spatial import cKDTree as Tree
from evaluate import Evaluator, ply
ROOT=Path(__file__).resolve().parents[1]


def diagnostic(key):
    with np.load(ROOT/'reference'/(key+'.npz')) as ref:
        evaluator=Evaluator(ref['scan'],ref['gt'])
        miss=evaluator.missing
        mask=lambda pts: Tree(pts).query(miss)[0] <= evaluator.tol
        comp=mask(ref['ComPC'])
        old=mask(ref['Previous'])
    current=mask(ply(ROOT/'clouds'/key/'eval16384.ply'))
    with np.load(ROOT/'inputs'/(key+'.npz')) as inputs:
        routes=np.stack([mask(inputs[str(r)]) for r in range(42,46)])
    reachable=routes.any(axis=0)
    assert np.sum(~current)==np.sum(~current&~reachable)+np.sum(~current&reachable)
    return dict(key=key,missing=len(miss),ComPC_pct=100*comp.mean(),previous_pct=100*old.mean(),
                new_pct=100*current.mean(),raw_union_pct=100*reachable.mean(),
                raw_hits_lost_n=np.sum(reachable & ~current),
                raw_absent_and_missed_n=np.sum(~reachable & ~current),
                novel_hits_n=np.sum(~reachable & current),
                compc_only_n=np.sum(comp & ~current),new_only_n=np.sum(current & ~comp),
                **{f'raw_{42+i}_pct':100*a.mean() for i,a in enumerate(routes)})


if __name__=='__main__':
    keys=list(json.loads((ROOT/'reference/index.json').read_text()))
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(diagnostic,keys))
    with (ROOT/'metrics/diagnostic.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
