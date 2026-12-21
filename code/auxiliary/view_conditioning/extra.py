"""Frozen scan experiment. No surface evaluation data used at generation time."""
from pathlib import Path
import os, sys, subprocess, json, time, datetime, shutil, fcntl, traceback
import adapter as a
W=Path(os.environ.get("RUN_ROOT",str(Path(__file__).resolve().parent)))
jobs={j["scene"]:j for j in a.read(W/"plan.json")["jobs"]}
ids=[("06830_headroom","06830",110)]
prior="Show a complete push-along toddler tricycle stroller in profile. Its most prominent feature is a very tall upright parent push bar behind the seat, with a large rounded open loop grip raised high over the back of the vehicle. The push bar is attached to the rear of the trike and extends up into the blank upper half of this picture. Keep the three wheels, seat, low handlebars and proportions from the depth map below. The entire stroller and the top of the handle are visible. White studio background, no canopy and no people."
def do(tag,stage,folder):
    key,scene,cam=next(t for t in ids if t[0]==tag)
    job=jobs[scene]
    core=a.load(a.FRESH/"run_strict.py",W)
    core.C=W
    core.CODE=W/'official_checkout'
    core.INPUTS=folder/'inputs'
    core.O=folder/'out'
    out=core.O/scene
    out.mkdir(exist_ok=True,parents=True)
    a.check_file(core.CODE/'data'/(scene+'.ply'), job["raw_sha"])
    if stage=="image":
        import yaml, torch, numpy as np, logging
        from munch import Munch
        from PIL import Image
        logging.basicConfig(level=logging.INFO)
        sys.path.insert(0,str(core.CODE));os.chdir(core.CODE)
        import DepthPrompting as depth
        from utils.dataUtils import load_xyz
        cfg=Munch.fromDict(yaml.safe_load((core.CODE/'configs/config.yaml').read_text()))
        cfg.output_path=str(core.INPUTS)
        dest=core.INPUTS/scene;dest.mkdir(exist_ok=False,parents=True)
        xyz,rgb=load_xyz(str(core.CODE/'data'/(scene+'.ply')))
        assert len(xyz)==job['input_count']
        obj={'06830':'Kid tricycle','cow':'cow figurine','max-planck':'Max Planck bust'}[scene]
        depth.getCategory=lambda f:obj
        dp=depth.DepthPrompting(cfg)
        prompt=prior if True else job['prompt']
        dp.depth2Image._build_prompt=lambda flag:prompt
        dp.viewpoint_select=lambda xyz:cam
        orig=dp.getUvs
        def lower(*args,**kw):
            uv,dep,p=orig(*args,**kw)
            uv=(uv-.5)*.82+.5
            uv[...,1]-=.155
            assert float(uv.min())>0 and float(uv.max())<1
            return uv,dep,p
        dp.getUvs=lower
        core.rng(job['seed'])
        tensor=lambda x:torch.as_tensor(xyz if x is None else x,dtype=torch.float32,device=cfg.device)
        dp.getImage(xyz=tensor(xyz),flag=scene,rgb=None if rgb is None else tensor(rgb),depth_gen=True,img_gen=True)
        assert all((dest/t).is_file() for t in a.DEPTH_FILES)
        vp=np.load(dest/'viewpoint.npy')
        assert np.isfinite(vp).all()
        im=Image.open(dest/'img.png')
        im.verify()
        record=dict(scene=scene,key=key,raw_scan_sha256=job['raw_sha'],raw_point_count=len(xyz),image_global_seed=job['seed'],
            category=obj,camera_index=cam,uv_scale=.82,uv_y_shift=-.155,viewpoint=vp.tolist(),prior_added=True,prompt=prompt,
            image_size=list(im.size),config=dict(cfg),GT_used_for_computation=False,manual_exploratory_prompt=True,
            inference_steps=dp.depth2Image.step,files={t.name:core.sha(t)for t in dest.iterdir() if t.is_file()})
        print(record['image_size'],vp,flush=True)
        a.write(dest/'image_generation.json',record)
    elif stage=='generate':
        core.generate(scene)
        assert [(t['role'],t['seed']) for t in a.read(out/'generation.json')['candidates']]==list(zip(a.ROLES,[42,43,44,45]))
    else:
        role=stage.split('_',1)[1]
        assert role in a.ROLES
        core.register(scene,role)
        import numpy as np
        with np.load(out/stage/'aligned.npz') as z:
            assert z['target_pcd_xyz'].shape==(163840,3) and np.isfinite(z['target_pcd_xyz']).all()
            print('registered',role,'extent',z['target_pcd_xyz'].min(0),z['target_pcd_xyz'].max(0))
def drive():
    fd=(W/'experiment.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    order=[(tag,'image')for tag,_,_ in ids]+[(tag,x)for tag,_,_ in ids for x in ['generate']+['registration_'+r for r in a.ROLES]]
    failures=set()
    for ii,(tag,stage) in enumerate(order):
        if tag in failures:continue
        f=W/tag;f.mkdir(exist_ok=True)
        mark=f/(stage+'.ok')
        if mark.exists():continue
        log=f/(stage+'.log')
        start=time.time()
        print(datetime.datetime.now().isoformat(),tag,stage,flush=True)
        a.write(W/'extra_status.json',dict(pid=os.getpid(),tag=tag,stage=stage,completed=sum((W/t/(s+'.ok')).exists()for t,s in order),total=len(order),failed=list(failures),log=str(log)))
        with log.open('ab')as fp:
            proc=subprocess.run([sys.executable,'-u',str(W/'extra.py'),tag,stage],stdout=fp,stderr=subprocess.STDOUT,cwd=f,pass_fds=(fd.fileno(),))
        if proc.returncode:
            failures.add(tag)
            print('FAILED',tag,stage,proc.returncode,flush=True)
            if len(failures)>=2:break
        else:
            a.write(mark,dict(seconds=time.time()-start))
            print('finished',tag,stage,round(time.time()-start),flush=True)
    a.write(W/'extra_status.json',dict(state='needs_review' if failures else 'registered',completed=sum((W/t/(s+'.ok')).exists()for t,s in order),total=len(order),failed=list(failures),seconds=time.time()-started))
if __name__=='__main__':
    if len(sys.argv)==1:drive()
    else:do(sys.argv[1],sys.argv[2],W/sys.argv[1])
