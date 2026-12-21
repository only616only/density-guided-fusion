"""Reproducible six-column, 18-scene point-cloud comparison. Needs numpy, Pillow and a C++17 compiler."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import argparse, csv, ctypes, hashlib, json, os, platform, subprocess, tempfile, time
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'output/点云质量优化_20261215'
GROUPS=[
 [('synthetic_teapot','Teapot',0,-6),('synthetic_horse','Horse',-72,10),('redwood_05452','Out-Chair',50,19),
  ('synthetic_bimba','Bimba',18,-6),('synthetic_max-planck','Max-Planck',28,9),('redwood_06188','Vespa',70,15)],
 [('synthetic_armadillo','Armadillo',-25,8),('synthetic_cow','Cow',65,13),('synthetic_homer','Homer',-23,9),
  ('synthetic_nefertiti','Nefertiti',35,9),('synthetic_ogre','Ogre',26,10),('synthetic_stanford-bunny','Bunny',70,15)],
 [('redwood_05117','Old-Chair',-72,18),('redwood_09639','Exe-Chair',70,15),('redwood_06145','Table',38,15),
  ('redwood_07306','Off-Can',34,11),('redwood_06127','Vase',40,13),('redwood_06830','Tricycle',38,14)]
]
LOOKUP={r[0]:r for page in GROUPS for r in page}
ORDER="""redwood_06145 redwood_09639 redwood_05452 redwood_05117 redwood_06127 redwood_07306 redwood_06188 redwood_06830
synthetic_horse synthetic_max-planck synthetic_armadillo synthetic_cow synthetic_homer synthetic_teapot synthetic_stanford-bunny synthetic_nefertiti synthetic_bimba synthetic_ogre""".split()
GROUPS=[[LOOKUP[k]for k in ORDER[a:b]] for a,b in [(0,4),(4,8),(8,13),(13,18)]]
KEYS=[r[0] for page in GROUPS for r in page]
assert len(set(KEYS))==len(KEYS)==18
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
DEFAULT_W=620
ROW_H=504
RADIUS=2.94
COLNAMES=['Partial','PoinTr','GenPC','ComPC','Ours','Reference shape']
CODES=['scan','PoinTr','GenPC','ComPC','Ours','gt']
def ply(f):
    with f.open('rb') as s:
        head=[]
        for _ in range(128):
            text=s.readline().decode('ascii').strip()
            head.append(text)
            if text=='end_header':break
        assert head[0]=='ply' and head[-1]=='end_header', f
        n=next(int(t.split()[-1]) for t in head if t.startswith('element vertex '))
        if 'ascii' in head[1]:return np.loadtxt(s,max_rows=n)[:,:3]
        assert 'binary_little_endian' in head[1]
        fmt={'float':'<f4','double':'<f8','uchar':'u1','uint8':'u1','float32':'<f4','float64':'<f8','int':'<i4'}
        fields=[]
        for t in head[head.index(f'element vertex {n}')+1:]:
            if t.startswith('element '):break
            if t.startswith('property '):
                _,ty,name=t.split(); fields.append((name,fmt[ty]))
        buf=np.fromfile(s,dtype=fields,count=n)
        assert len(buf)==n
        return np.column_stack([buf[k] for k in 'xyz'])
def sources(data,key):
    rf=data.base/'comparators'/(key+'.npz')
    new=data.new/key/'eval16384.ply'
    with np.load(rf,allow_pickle=False) as r:
        arrays=[ply(new) if method=='Ours' else r[method] for method in CODES]
    arrays=[np.asarray(x,dtype=np.float64) for x in arrays]
    for i,x in enumerate(arrays):
        assert x.ndim==2 and x.shape[1]==3 and len(x)>=16 and np.isfinite(x).all(),(key,i,x.shape)
        if 1<=i<=4:assert x.shape==(16384,3),(key,i,x.shape)
    meta=dict(points=[len(x) for x in arrays],reference_unique=len(np.unique(arrays[-1],axis=0)),
          file_sha256=dict(reference_npz=SHA(rf),revised_ply=SHA(new)),
          xyz64_sha256=[hashlib.sha256(x.astype('<f8').tobytes()).hexdigest() for x in arrays])
    return arrays,meta

def compile_kernel(tmp):
    compiler=os.environ.get('CXX','c++')
    lib=Path(tmp)/'spheres.so'
    command=[compiler,'-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(HERE/'cloud.cpp'),'-o',str(lib)]
    env=dict(os.environ,TMPDIR=str(tmp),CLANG_MODULE_CACHE_PATH=str(Path(tmp)/'clang-modules'))
    subprocess.run(command,env=env,check=True)
    f=ctypes.CDLL(str(lib)).cloud_render
    f.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,
        ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(dtype=np.uint8,ndim=3,flags='C_CONTIGUOUS')]
    f.restype=ctypes.c_int
    return f

def make_row(data,entry,kernel):
    key,label,yaw,pitch=entry
    xyz,meta=sources(data,key)
    a,b=np.deg2rad([yaw,pitch])
    c,s=np.cos(a),np.sin(a);u,v=np.cos(b),np.sin(b)
    # Matrix acts on column vectors. Raster x rightward, raster y downward, z toward viewer.
    R=np.array([[c,0,-s],[s*v,-u,c*v],[s*u,v,c*u]])
    projected=[x@R.T for x in xyz]
    whole=np.vstack(projected)
    lo=whole.min(0);hi=whole.max(0);mid=(lo+hi)*.5;span=hi-lo
    w,h=DEFAULT_W,ROW_H
    f=data.ss
    sc=.91*min(w/span[0],h/span[1])
    meta.update(name=label,yaw_deg=yaw,pitch_deg=pitch,projection_xyz=R.tolist(),center_after_rotation=mid.tolist(),
                pixels_per_world_unit=sc,center_pixel_xy=[(w-1)*.5,(h-1)*.5],point_radius_pixels=RADIUS,
                shared_projected_bounds=[lo.tolist(),hi.tolist()],panel_size_px=[w,h])
    ims=[]
    for x in projected:
        screen=np.ascontiguousarray((x-mid)*(sc*f)+[(w*f-1)*.5,(h*f-1)*.5,0])
        px=np.full((h*f,w*f,3),255,np.uint8)
        rc=kernel(screen,len(screen),w*f,h*f,RADIUS*f,px)
        if rc:raise ValueError((key,rc,'bad input or clipped points'))
        if not np.any(px<250): raise ValueError((key,'empty output'))
        frame=Image.fromarray(px)
        if f!=1:frame=frame.resize((w,h),Image.Resampling.LANCZOS)
        ims.append(frame)
    meta['panel_rgb_sha256']=[hashlib.sha256(im.tobytes()).hexdigest() for im in ims]
    for j in range(len(CODES)):
        for i in range(j):
            if meta['xyz64_sha256'][i]==meta['xyz64_sha256'][j]:
                assert meta['panel_rgb_sha256'][i]==meta['panel_rgb_sha256'][j],(key,i,j)
    return key,meta,ims

@lru_cache(None)
def font(size,bold=False,serif=True):
    folder=Path('/System/Library/Fonts/Supplemental')
    face='Times New Roman' if serif else 'Arial'
    fontpath=folder/(face+(' Bold' if bold else '')+'.ttf')
    if not fontpath.is_file():fontpath=('DejaVuSerif' if serif else 'DejaVuSans')+('-Bold' if bold else '')+'.ttf'
    return ImageFont.truetype(str(fontpath),size)
def assemble(batch,rows,output):
    outside=38;left=286;gap=10;top=34;head=104;rpad=16
    w=2*outside+left+6*DEFAULT_W+5*gap
    h=2*top+head+len(rows)*(ROW_H+rpad)
    image=Image.new('RGB',(w,h),'white')
    graph=ImageDraw.Draw(image)
    ink='#142737';neutral='#526471'
    def cap(x,y,t,n=46,b=False,ser=True,color=ink,maxwidth=DEFAULT_W-10):
        ft=font(n,b,ser)
        l,u,r,v=graph.textbbox((0,0),t,font=ft)
        if r-l>maxwidth:raise ValueError((t,r-l,maxwidth))
        graph.text((round(x-(r+l)*.5),round(y-(v+u)*.5)),t,font=ft,fill=color)
    def line(y,color,width):graph.line((outside,y,w-outside,y),fill=color,width=width)
    def x(j):return outside+left+j*(DEFAULT_W+gap)
    line(top,ink,4)
    cap(outside+left*.46,top+head*.49,'Scene',47,True)
    for j,t in enumerate(COLNAMES):cap(x(j)+DEFAULT_W*.5,top+head*.49,t,51,True,color='#0F42A4' if j==4 else ink)
    line(top+head,ink,3)
    for i,(k,s,ims) in enumerate(rows):
        y=top+head+i*(ROW_H+rpad)
        cy=y+(ROW_H+rpad)/2
        mid=outside+left*.46
        ds='Synthetic' if k.startswith('synthetic_') else 'Redwood'
        tag=ds if ds=='Synthetic' else ds+' '+k.split('_')[1]
        cap(mid,cy-19,s['name'],42,True,maxwidth=left-16)
        cap(mid,cy+36,tag,26,False,False,neutral,left-16)
        for j,im in enumerate(ims):image.paste(im,(x(j),y+rpad//2))
        line(y+ROW_H+rpad,'#c9d4db',2)
    line(h-top,ink,4)
    prefix='comparison_'+str(batch).zfill(2)
    image.save(output/(prefix+'.png'),dpi=(300,300),compress_level=3)
    image.resize((1450,round(1450*h/w)),Image.Resampling.LANCZOS).save(output/(prefix+'_preview.png'),compress_level=3)
    return dict(file=prefix+'.png',preview=prefix+'_preview.png',sha256=SHA(output/(prefix+'.png')),
                scenes=[key for key,s,v in rows],size=[w,h])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new',required=True,type=Path,help='Directory containing {key}/eval16384.ply for the revised rows')
    parser.add_argument('--base',default=HERE.parent,type=Path,help='Directory holding the comparison subfolders')
    parser.add_argument('--out',required=True,type=Path,help='Destination for four PNGs, smaller previews, counts and metadata')
    parser.add_argument('--ss',type=int,choices=[1,2,3,4],default=3,help='Linear antialiasing factor')
    parser.add_argument('--workers',type=int,default=3)
    data=parser.parse_args()
    if not (data.new/'synthetic_teapot'/'eval16384.ply').is_file() and (data.new/'clouds').is_dir():data.new=data.new/'clouds'
    missing=[str(data.new/k/'eval16384.ply') for k in KEYS if not (data.new/k/'eval16384.ply').is_file()]
    if missing:parser.error('Missing point clouds: '+str(missing))
    data.out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    result=dict(columns=COLNAMES,projection='orthographic',sphere_radius_px=RADIUS,
        shading='16-neighbour PCA local normal and per-sphere diffuse light. No shadows, no ground plane.',
        supersample=data.ss,source_versions=dict(Pillow=PIL.__version__,numpy=np.__version__,platform=platform.platform()),
        code_sha256={f:SHA(HERE/f) for f in ('render.py','cloud.cpp')},scenes={},sheets=[])
    with tempfile.TemporaryDirectory(prefix='kernel_',dir=data.out.resolve()) as tmp:
        kernel=compile_kernel(tmp)
        with ThreadPoolExecutor(max_workers=max(1,data.workers)) as pool:
            for g,page in enumerate(GROUPS,1):
                rows=list(pool.map(lambda entry:make_row(data,entry,kernel),page))
                result['sheets'].append(assemble(g,rows,data.out))
                for key,meta,_ in rows: result['scenes'][key]=meta
                print('Sheet',g,[s[0] for s in rows],round(time.monotonic()-start,2),'s',flush=True)
    (data.out/'render_manifest.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    with (data.out/'counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csvout=csv.writer(f);csvout.writerow(['key','name',*CODES,'unique_reference'])
        for key,r in result['scenes'].items():csvout.writerow([key,r['name'],*r['points'],r['reference_unique']])
    errors={key:r['points'][-1] for key,r in result['scenes'].items() if r['points'][-1]!=16384}
    print('18 scenes, 108 clouds. Reference point counts other than 16384:',errors,flush=True)
if __name__=='__main__':main()
