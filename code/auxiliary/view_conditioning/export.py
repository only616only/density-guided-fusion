from pathlib import Path
import numpy as np, hashlib,json,sys,time,os,shutil
from PIL import Image
W=Path(__file__).resolve().parent
dst=W/'exports'
dst.mkdir(exist_ok=True)
ts=['06830_prior','cow','max-planck','06830']
def ship(p,src):
    tmp=p.with_suffix('.temp')
    shutil.copyfile(src,tmp)
    digest=hashlib.sha256(tmp.read_bytes()).hexdigest()
    print(p.name,digest,flush=True)
    os.replace(tmp,p)
    q=p.with_suffix(p.suffix+'.sha256')
    q.write_text(digest+'  '+p.name+'\n')
def iterate():
    for t in ts:
        box=W/t
        scene=t.split('_')[0]
        im=box/'inputs'/scene
        if (box/'image.ok').is_file() and not (dst/(t+'.png.sha256')).is_file():
            for name,file in [('depth.png',t+'_depth.png'),('image_generation.json',t+'.json'),('img.png',t+'.png')]:
                ship(dst/file,im/name)
        if not all((box/('registration_'+r+'.ok')).is_file()for r in ['source','43','44','45']):continue
        file=dst/(t+'.npz')
        if file.with_suffix('.npz.sha256').is_file():continue
        arrays={}
        for r in ['source','43','44','45']:
            loc=box/'out'/scene/('registration_'+r)/'aligned.npz'
            with np.load(loc,allow_pickle=False)as f:
                if 'obs' in arrays:np.testing.assert_allclose(f['source_pcd_xyz'],arrays['obs'],atol=1.e-6,rtol=0)
                else:arrays['obs']=f['source_pcd_xyz']
                pts=f['target_pcd_xyz']
                assert pts.shape==(163840,3) and np.isfinite(pts).all()
                arrays['42'if r=='source'else r]=pts
        buf=box/'bundle.npz'
        np.savez_compressed(buf,**arrays)
        ship(dst/(t+'_generation.json'),box/'out'/scene/'generation.json')
        ship(dst/file,buf)
if __name__=='__main__':
    for i in range(600):
        iterate()
        if all((dst/(t+'.npz.sha256')).is_file() for t in ts):break
        time.sleep(12)
