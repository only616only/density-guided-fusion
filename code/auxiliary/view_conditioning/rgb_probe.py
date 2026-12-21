"""Additional manually prompted image-only diagnostics, isolated from the main run."""
from pathlib import Path
import time,os,json,subprocess,sys,shutil,hashlib
import adapter as a
W=Path(__file__).resolve().parent
os.environ['RUN_ROOT']=str(W)
def wait():
    for _ in range(600):
        state=a.read(W/'status.json')
        mem=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0].strip())
        if (state.get('stage') in ('registration_source','registration_43') or state.get('state')=='registered') and mem>=24576:return
        time.sleep(8)
    raise RuntimeError('No free window')
if __name__=='__main__':
    wait()
    import numpy as np
    from PIL import Image
    core=a.load(a.FRESH/'run_strict.py',W)
    code=W/'official_checkout';os.chdir(code);sys.path.insert(0,str(code))
    from tools.qwen_depth import Qwen_depth
    import torch
    prompts=[
      "Edit this photograph. Add one very long silver metal push pole rising from behind the black seat on the right, reaching nearly to the very top of this image, with a large black oval loop grip at its upper end. The pole is upright and visibly taller than the entire child's tricycle. Keep the existing bicycle body, wheels, seat and viewpoint exactly where they are. White background.",
      "在这辆儿童三轮车的后座背后加上一根很长的银色金属推杆，推杆从车身后部向上伸到画面顶端附近，顶端有一个很大的黑色椭圆形环状把手，方便家长站着推车。原来的轮子、座椅、车头和车架的位置和大小都保持原样。上方的空白区域要有高高的长杆和把手。白色背景，产品照片。"
    ]
    engine=Qwen_depth(torch.device('cuda'))
    src=W/'06830/inputs/06830'
    spec=a.read(src/'image_generation.json')
    a.check_file(src/'img.png',spec['files']['img.png'])
    canvas=Image.new('RGB',(1024,1024),'white')
    size=704;left=160;top=288
    canvas.paste(Image.open(src/'img.png').convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(left,top))
    for j,prompt in enumerate(prompts):
        tag='06830_rgb'+str(j+1)
        folder=W/tag;dest=folder/'inputs/06830'
        dest.mkdir(exist_ok=False,parents=True)
        for t in a.DEPTH_FILES:
            a.check_file(src/t,spec['files'][t])
            if t.endswith('.png'):
                x=Image.open(src/t);n=x.size[0]
                out=Image.new(x.mode,x.size,0)
                out.paste(x.resize((n*size//1024,)*2,Image.Resampling.NEAREST),(n*left//1024,n*top//1024))
                out.save(dest/t)
            elif t=='point_uv.npy':
                uv=np.load(src/t)
                uv=uv*(size/1024)
                uv[...,0]+=left/1024;uv[...,1]+=(1024-size-top)/1024
                assert uv.min()>0 and uv.max()<1
                np.save(dest/t,uv)
            else:shutil.copy2(src/t,dest/t)
        canvas.save(folder/'condition.png')
        engine._build_prompt=lambda flag:prompt
        core.rng(42)
        image=engine.generate(canvas.copy(),'tricycle edit',size=1024)
        assert image.size==(1024,1024)
        image.save(dest/'img.png')
        meta=dict(spec)
        meta.update(key=tag,manual_exploratory_prompt=True,prior_added=True,edit_of='06830',
            prior_rgb_sha256=spec['files']['img.png'],prompt=prompt,image_global_seed=42,
            input_condition_sha256=core.sha(folder/'condition.png'),affine_px=[size,left,top],
            config={**spec['config'],'output_path':str(folder/'inputs')},
            files={p.name:core.sha(p) for p in dest.iterdir() if p.is_file()})
        a.write(dest/'image_generation.json',meta)
        a.write(folder/'image.ok',{'manual_prompt':True})
        image.resize((512,512)).save(folder/'preview.png')
        print('READY',tag,flush=True)

