"""Queue one secondary run for the first image-only RGB edit with original layout."""
import os, json, time, sys, fcntl, shutil, subprocess
from pathlib import Path
w=Path(__file__).resolve().parent
os.environ['RUN_ROOT']=str(w)
import experiment as e
import adapter as a
tag='06830_rgb1'
f=w/tag
e.ids=[(tag,'06830',97)]
if len(sys.argv)>1:
    e.do(tag,sys.argv[1],f)
else:
    now=time.time()
    fd=(w/'experiment.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX)
    if a.read(w/'status.json').get('state')!='registered':
        raise RuntimeError('Check main run before exploratory job')
    assert shutil.disk_usage(w).free>24*1024**3
    assert (f/'image.ok').exists()
    src=f/'inputs/06830'
    meta=a.read(src/'image_generation.json')
    assert meta['manual_exploratory_prompt'] and meta['edit_of']=='06830'
    for k,v in meta['files'].items():a.check_file(src/k,v)
    start=time.time()
    steps=['generate']+['registration_'+r for r in a.ROLES]
    for i,stage in enumerate(steps):
        log=f/(stage+'.log');done=f/(stage+'.ok')
        if done.is_file():continue
        row=dict(tag=tag,stage=stage,pid=os.getpid(),completed=i,total=len(steps),log=str(log))
        a.write(w/'rgb_status.json',row)
        print(time.ctime(),stage,flush=True)
        ts=time.time()
        with log.open('xb') as fp:
            subprocess.run([sys.executable,'-u',w/'rgb_run.py',stage],cwd=f,stdout=fp,stderr=subprocess.STDOUT,check=True,pass_fds=(fd.fileno(),))
        a.write(done,dict(seconds=time.time()-ts))
    import export
    export.ts=[tag]
    export.dst=w/'rgb_exports'
    export.dst.mkdir(exist_ok=True)
    export.iterate()
    a.write(w/'rgb_status.json',dict(tag=tag,completed=len(steps),total=len(steps),state='registered',waited=start-now,seconds=time.time()-start))
    print(time.ctime(),'RGB_EXPERIMENT_READY',flush=True)
