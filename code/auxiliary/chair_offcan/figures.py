"""Generate same-view preview, matched detail crops, and the local four-row draft."""
import csv
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from render import ply, compile_kernel, font
from cloudio import sha

O=Path(__file__).resolve().parents[1]
C=O/'comparison'
OUT=O/'figures'
OUT.mkdir(exist_ok=True)
MANIFEST=json.loads((C/'camera.json').read_text())
M=MANIFEST['scenes']
KEYS=list(M.keys())
S=3
L=Image.Resampling.LANCZOS
INK='#142737'
MID='#4b6172'
BLUE='#0F42A4'
RULE='#bfd1dc'
LABELS=['ComPC','Ours (previous)','Ours (revised)','Reference shape']
DRAFT=Image.open(C/'Redwood_previous.png').convert('RGB')
assert DRAFT.size==(4132,2252)
arrs={}; panels={}; data={}; extra={}
for k in KEYS:
    z=np.load(C/(k+'.npz'))
    y=O/'clouds'/k/'eval16384.ply'
    x=C/(k+'_previous.ply')
    meta=M[k]
    assert meta['file_sha256']['revised_ply']==sha(x)
    assert meta['file_sha256']['reference_npz']==sha(C/(k+'.npz'))
    arrs[k]=[z['ComPC'],ply(x),ply(y),z['gt']]
    assert all(v.shape==(16384,3) for v in arrs[k])
    data[k]=dict(ply_sha256=sha(y),camera=meta['projection_xyz'],reference_camera=C.name+'/camera.json')
def view(a,b):
    a,b=np.deg2rad([a,b])
    c,s=np.cos(a),np.sin(a);u,v=np.cos(b),np.sin(b)
    return np.array([[c,0,-s],[s*v,-u,c*v],[s*u,v,c*u]])
def render(kernel,key,xyz,alternative=None):
    m=M[key]
    w,h=m['panel_size_px']
    R,mid,sc=alternative or (np.array(m['projection_xyz']),np.array(m['center_after_rotation']),m['pixels_per_world_unit'])
    screen=np.ascontiguousarray((xyz.astype(float)@R.T-mid)*(sc*S)+[(w*S-1)*.5,(h*S-1)*.5,0])
    canvas=np.full((h*S,w*S,3),255,'u1')
    assert kernel(screen,len(screen),w*S,h*S,m['point_radius_pixels']*S,canvas)==0
    return Image.fromarray(canvas)
def make_panels(kernel):
    for r,key in enumerate(KEYS):
        m=M[key]
        panels[key]=[render(kernel,key,x) for x in arrs[key]]
        # Enforce byte equality with original raster for all three unchanged columns.
        row=1+2*r
        for i,j in [(0,3),(1,4),(3,5)]:
            previous=panels[key][i].resize((620,504),L)
            assert hashlib.sha256(previous.tobytes()).hexdigest()==m['panel_rgb_sha256'][j]
            x=324+630*j
            y=146+520*row
            assert previous.tobytes()==DRAFT.crop((x,y,x+620,y+504)).tobytes()
        az,el=(135,0) if r==0 else (34,63)
        mat=view(az,el)
        points=np.vstack(arrs[key])@mat.T
        mid=.5*(points.min(0)+points.max(0))
        scale=.91*min(620/np.ptp(points[:,0]),504/np.ptp(points[:,1]))
        alt=(mat,mid,scale)
        data[key]['secondary']=dict(yaw=az,pitch=el,center=mid.tolist(),scale=scale)
        extra[key]=[render(kernel,key,x,alt) for x in arrs[key]]
    original=np.asarray(DRAFT).copy()
    mask=np.zeros(original.shape[:2],dtype=bool)
    for i,key in enumerate(KEYS):
        x=324+630*4
        y=146+520*(1+2*i)
        DRAFT.paste(panels[key][2].resize((620,504),L),(x,y))
        mask[y:y+504,x:x+620]=True
    assert not np.any(np.asarray(DRAFT)[~mask]!=original[~mask])
    store(DRAFT,'Redwood_4',1600)
def store(im,stem,w=1560):
    im.save(OUT/(stem+'.png'),dpi=(300,300),compress_level=5)
    im.resize((w,round(im.height*w/im.width)),L).save(OUT/(stem+'_preview.png'),compress_level=5)
def table(stem,rows,panel_width=850):
    pad=54;label=406;gap=32
    left=pad+label
    width=pad*2+label+4*panel_width+gap*3
    head=175
    height=pad*2+head+sum(r[3] for r in rows)
    out=Image.new('RGB',(width,height),'white')
    draw=ImageDraw.Draw(out)
    def text(x,y,t,n,b=False,col=INK,serif=True,limit=panel_width-4):
        f=font(n,b,serif)
        l,u,r,v=draw.textbbox((0,0),t,font=f)
        assert r-l<limit,(t,r-l,limit)
        draw.text((int(x-(r+l)/2),int(y-(v+u)/2)),t,fill=col,font=f)
    def rule(y,w=5,c=INK):
        draw.line((pad,y,width-pad,y),fill=c,width=w)
    rule(pad,7)
    text(pad+label*.45,pad+head*.485,'Scene',73,True)
    for j,s in enumerate(LABELS):
        text(left+j*(panel_width+gap)+panel_width/2,pad+head*.485,s,72,True,BLUE if j==2 else INK)
    y=pad+head
    rule(y)
    for k,t,images,ht,crop in rows:
        text(pad+label*.456,y+ht*.5-34,M[k]['name'],65,True,limit=label-12)
        text(pad+label*.456,y+ht*.5+49,t,39,False,MID,False,label-10)
        for j,x in enumerate(images):
            part=x.crop(tuple(round(v*S) for v in crop))
            factor=min(panel_width/part.width,(ht-40)/part.height)
            sz=(round(part.width*factor),round(part.height*factor))
            p=part.resize(sz,L)
            out.paste(p,(left+j*(panel_width+gap)+(panel_width-p.width)//2,y+(ht-p.height)//2))
        y+=ht
        rule(y,3,RULE)
    rule(y,7)
    store(out,stem,1660)
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        make_panels(compile_kernel(tmp))
    chair,can=KEYS
    table('before_after',[(k,'Redwood '+k[-5:],panels[k],1000,(87,0,533,504)) for k in KEYS])
    table('closeups',[
        (chair,'Seat joint',panels[chair],600,(199,179,429,329)),
        (chair,'Side view',extra[chair],1000,(88,0,532,504)),
        (can,'Upper rim',panels[can],425,(113,6,513,187)),
        (can,'Top view',extra[can],950,(70,0,550,504))],920)
    (OUT/'render_check.json').write_text(json.dumps(dict(scenes=data,original_rgb_verified=True,
        untouched_redwood_pixels_equal=True,inputs=LABELS,supersampling=S,radius_px=2.94,
        renderer_sha256=sha(Path(__file__).with_name('cloud.cpp')),plots={f.name:sha(f) for f in OUT.glob('*.png')}),indent=2)+'\n')
    print('All fixed-view panels verified and all other pixels of the four-row figure unchanged.')
