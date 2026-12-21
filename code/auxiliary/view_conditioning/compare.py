"""Orthographic two-view comparison of the Dec. 15 camera experiment.

Run with the experiment tags, e.g. compare.py 06830 cow max-planck --out figures
For a new experiment, use tag:scene_key or a tag with an existing finished.json.
"""
import argparse, csv, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, __version__ as pil_version

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in (HERE,*HERE.parents,Path.cwd()) if (p/'output/曲面补全验证_20261215/code/render.py').is_file())
PRE=ROOT/'output/曲面补全验证_20261215'
REF=ROOT/'output/点云质量优化_20261215/reference'
NEW=ROOT/'output/新视角补全实验_20261215'
spec=importlib.util.spec_from_file_location('reference_renderer',PRE/'code/render.py')
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
W,H,RAD=r.DEFAULT_W,r.ROW_H,r.RADIUS
KEYS={'06830':'redwood_06830','06830_prior':'redwood_06830','06830_headroom':'redwood_06830',
      'cow':'synthetic_cow','max-planck':'synthetic_max-planck'}
NAMES={k:n for group in r.GROUPS for k,n,*_ in group}
LABELS={'06830':'Original prompt','cow':'Original prompt','max-planck':'Original prompt',
        '06830_prior':'Manual prompt','06830_headroom':'Manual + shift'}
# Fixed display angles in degrees. No point cloud is transformed individually.
VIEWS={'redwood_06830':[(38,14),(-95,3)], 'synthetic_cow':[(65,13),(-116,5)],
       'synthetic_max-planck':[(28,9),(-86,2)]}
HEAD=['Partial scan','ComPC','Ours (previous)','Ours (new)','Reference (GT)']
SHA=lambda data:hashlib.sha256(data).hexdigest()

def load(specification,root):
    tag,_,key=specification.partition(':')
    d=root/tag
    done=d/'finished.json'
    marked=json.loads(done.read_text()).get('key') if done.exists() else None
    key=key or KEYS.get(tag) or marked
    if not key or (marked and marked!=key):raise ValueError((specification,marked,'Missing or inconsistent scene key'))
    files=[REF/(key+'.npz'),PRE/'clouds'/key/'eval16384.ply',d/'clouds'/key/'eval16384.ply']
    with np.load(files[0],allow_pickle=False) as z:
        clouds=[z['scan'],z['ComPC'],r.ply(files[1]),r.ply(files[2]),z['gt']]
    clouds=[np.asarray(x,dtype='<f8') for x in clouds]
    for i,x in enumerate(clouds):
        if x.ndim!=2 or x.shape[1]!=3 or len(x)<16 or not np.isfinite(x).all():
            raise ValueError((specification,i,x.shape))
        if i in (1,2,3) and len(x)!=16384:raise ValueError((specification,i,len(x)))
    record=dict(tag=tag,key=key,points=list(map(len,clouds)),xyz64_sha256=[SHA(x.tobytes()) for x in clouds],
                files=[dict(path=os.path.relpath(f,ROOT),sha256=r.SHA(f)) for f in files],views=[])
    return record,clouds

def project(clouds,yaw,pitch):
    a,b=np.deg2rad([yaw,pitch])
    c,s=np.cos(a),np.sin(a)
    u,v=np.cos(b),np.sin(b)
    m=np.array([[c,0,-s],[s*v,-u,c*v],[s*u,v,c*u]])
    return m,[x@m.T for x in clouds]

def rasterize(kernel,ss,center,scale,x):
    coords=np.ascontiguousarray((x-center)*(ss*scale)+[(W*ss-1)*.5,(H*ss-1)*.5,0])
    pixels=np.full((H*ss,W*ss,3),255,np.uint8)
    rc=kernel(coords,len(x),W*ss,H*ss,RAD*ss,pixels)
    if rc!=0 or not np.any(pixels<250):raise ValueError(('Clipped or empty panel',rc))
    img=Image.fromarray(pixels)
    return img.resize((W,H),Image.Resampling.LANCZOS) if ss>1 else img

def render(cases,kernel,ss,pool):
    # One scale per scene across both views and all included variants. The shared
    # frame uses only bounding extents. It performs no registration or fitting.
    by_view={}
    for record,clouds in cases:
        k=record['key']
        for view in VIEWS.get(k,[(38,14),(-95,3)]):
            m,points=project(clouds,*view)
            by_view.setdefault((k,view),[]).append((record,m,points))
    scales={}
    frames={}
    for (k,v),jobs in by_view.items():
        allpoints=np.vstack([x for _,_,clouds in jobs for x in clouds])
        lo,hi=allpoints.min(0),allpoints.max(0)
        frames[k,v]=(lo+hi)*.5
        scale=.91*min(W/(hi-lo)[0],H/(hi-lo)[1])
        scales[k]=min(scale,scales.get(k,scale))
    rows={}
    pixel_audit={}
    for (k,view),jobs in by_view.items():
        center,scale=frames[k,view],scales[k]
        for rec,m,points in jobs:
            ims=list(pool.map(lambda x:rasterize(kernel,ss,center,scale,x),points))
            sha=[SHA(im.tobytes()) for im in ims]
            for geom,digest in zip(rec['xyz64_sha256'],sha):
                if pixel_audit.setdefault((k,view,geom),digest)!=digest:
                    raise ValueError('Inconsistent rendering for identical point sets')
            rec['views'].append(dict(yaw_deg=view[0],pitch_deg=view[1],projection=m.tolist(),
                 pixels_per_unit=scale,frame_center=center.tolist(),rgb_sha256=sha))
            rows.setdefault(rec['tag'],[]).append(ims)
    return rows

def sheet(cases,rows,out,labels):
    pad=38;left=332;gap=10;hh=104;dy=16;foot=97
    w=pad*2+left+5*W+4*gap
    bottom=pad+hh+len(cases)*2*(H+dy)
    h=bottom+foot+pad
    page=Image.new('RGB',(w,h),'white')
    pen=ImageDraw.Draw(page)
    ink='#142737';muted='#465c6e'
    def cap(x,y,text,size,bold=False,serif=True,colour=ink,maxw=W-8):
        while size>14:
            f=r.font(size,bold,serif)
            l,t,u,b=pen.textbbox((0,0),text,font=f)
            if u-l<=maxw:break
            size-=1
        if u-l>maxw:raise ValueError('Shorten label for '+text)
        pen.text((round(x-(u+l)*.5),round(y-(t+b)*.5)),text,font=f,fill=colour)
    def rule(y,color=ink,n=3,start=pad):pen.line((start,y,w-pad,y),fill=color,width=n)
    def x(i):return pad+left+i*(W+gap)
    rule(pad,n=4)
    cap(pad+left*.47,pad+hh*.49,'Scene',48,True)
    for j,title in enumerate(HEAD):cap(x(j)+W*.5,pad+hh*.49,title,48,True)
    rule(pad+hh)
    for i,(record,_) in enumerate(cases):
        name=record['tag'];key=record['key']
        label=record['label']=labels.get(name,LABELS.get(name,name))
        y=pad+hh+2*i*(H+dy)
        for v,(meta,clouds) in enumerate(zip(record['views'],rows[name])):
            top=y+v*(H+dy)
            for j,im in enumerate(clouds):page.paste(im,(x(j),top+dy//2))
            cx=pad+left*.47;cy=top+(H+dy)*.5
            cap(cx,cy-66,NAMES.get(key,key),43,True,maxw=left-20)
            cap(cx,cy-7,label,30,False,False,muted,left-20)
            cap(cx,cy+55,'View '+('AB'[v]),31,True,False,muted,left-20)
            if v==0:rule(top+H+dy,'#d5dee4',2)
        rule(y+2*(H+dy),'#8fa2ad',3)
    rule(bottom,n=4)
    cap(w*.5,bottom+foot*.54,
        'Each method outputs 16,384 points. Scan and GT keep their original counts. Both views share one scale per scene and a fixed point radius.',
        34,False,False,muted,w-2*pad)
    page.save(out/'comparison.png',dpi=(300,300),compress_level=3)
    page.resize((1740,round(h*1740/w)),Image.Resampling.LANCZOS).save(out/'preview.png')
    return dict(pixels=[w,h],sha256=r.SHA(out/'comparison.png'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--root',type=Path,default=NEW,help='Folder with per-tag subdirectories')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--ss',type=int,default=3,choices=(1,2,3,4))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--label',action='append',default=[],help='Override secondary line with tag=text')
    args=p.parse_args()
    labels=dict(item.split('=',1) for item in args.label)
    cases=[load(t,args.root) for t in args.tags]
    if len({case['tag'] for case,_ in cases})!=len(cases):p.error('Pass each tag only once')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp, ThreadPoolExecutor(max(1,args.workers)) as pool:
        rows=render(cases,r.compile_kernel(tmp),args.ss,pool)
    result=sheet(cases,rows,out,labels)
    record=dict(sheet=result,columns=HEAD,panel_px=[W,H],radius_px=RAD,antialiasing=args.ss,projection='orthographic',
                numpy=np.__version__,pillow=pil_version,scenes=[m for m,_ in cases],
                code_sha256={f.name:r.SHA(f) for f in (Path(__file__),r.HERE/'render.py',r.HERE/'cloud.cpp')})
    (out/'render_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    with (out/'counts.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['tag','key',*HEAD])
        for m,_ in cases:wr.writerow([m['tag'],m['key'],*m['points']])
    print(out/'comparison.png',result,flush=True)

if __name__=='__main__':main()
