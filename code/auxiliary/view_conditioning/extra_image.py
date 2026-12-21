import time,os,subprocess,json
from pathlib import Path
import sys
W=Path(os.environ['RUN_ROOT'])
f=W/'06830_headroom'
for _ in range(720):
 state=json.load(open(W/'status.json'))
 mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0].strip())
 if (state.get('stage') in ('registration_source','registration_43','registration_44') and mem>=24576) or (state.get('state')=='registered' and mem>=24576):
    f.mkdir(exist_ok=False)
    with (f/'image.log').open('xb')as fp:
        subprocess.run([sys.executable,'-u',W/'extra.py',f.name,'image'],cwd=f,stdout=fp,stderr=subprocess.STDOUT,check=True)
    (f/'image.ok').write_text("{}")
    import export
    export.ts=[f.name]
    export.iterate()
    print('image done')
    break
 time.sleep(10)
