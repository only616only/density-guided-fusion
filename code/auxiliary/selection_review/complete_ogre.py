"""Complete the frozen 17-scene study without reselecting a screening threshold."""
import numpy as np
import hashlib,json,sys
from pathlib import Path
from prepare import prepare,OUT,CACHE,ROOT,TMP,fu,read
import compare,rebalance,surface,patches,validate
key='synthetic_ogre'
def run():
    prepare(key)
    z=dict(np.load(CACHE/(key+'.npz')))
    summary=read(ROOT/'output/consensus_tuning_20261211/ogre_tuned/summary.json')
    obs=z['obs']
    for label,mask in [('default',z['default']),('best',compare.tuned(key,z))]:
        native=np.vstack((obs,z['q'][mask]))
        ids=validate.canonical(native,16384)
        old=summary[label]
        assert hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()==old['mask_sha256']
        assert hashlib.sha256(ids.astype('<i4').tobytes()).hexdigest()==old['indices_sha256']
        if label=='best':
            folder=ROOT/'output/consensus_tuning_20261211/ogre_tuned/best_output'
            np.testing.assert_array_equal(native,fu.read_scan(folder/'native.ply'))
            np.testing.assert_array_equal(native[ids],fu.read_scan(folder/'eval16384.ply'))
        print('OGRE_HISTORIC_MASK_AND_FPS_VERIFIED',label,len(native)-len(obs))
    for module in (compare,rebalance,surface,patches):module.test(key)
    validate.verify((key,False))
    for file in ('native.ply','eval16384.ply'):
        assert fu.sha256(TMP/'frozen_check'/file)==fu.sha256(OUT/'clouds'/key/file)
    print('OGRE_FROZEN_AND_BATCH_PLY_BYTE_IDENTICAL')
if __name__=='__main__':run()
