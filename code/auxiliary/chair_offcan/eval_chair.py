"""Stand-alone diagnostics for 09639. Read-only. Never use as reconstruction input.

python eval_chair.py [eval16384.ply ...] [--csv report.csv]
Uses the original frame of all six columns, not renormalized per cloud.
White pixels are counted at pixel centers with the original disk radius,
before supersampling and shading. The GT mask excludes natural openings.
"""
from pathlib import Path
import argparse, json, re, io, csv, sys
import numpy as np
from scipy.spatial import cKDTree as Tree
from scipy.ndimage import label, binary_fill_holes, gaussian_filter1d

BASE=Path(__file__).resolve().parents[1]/'comparison'
KEY='redwood_09639'
REF=np.load(BASE/f'{KEY}.npz')
GT=REF['gt']
M=json.loads((BASE/'camera.json').read_text())['scenes'][KEY]
R=np.array(M['projection_xyz'])
S=M['pixels_per_world_unit']
r=M['point_radius_pixels']
YC,XC=np.mgrid[0:504,0:620]
DIAG=np.linalg.norm(np.ptp(GT,axis=0))
def project(x):
    return (x@R.T-np.array(M['center_after_rotation']))*S+np.array([*M['center_pixel_xy'],0])
def read(path):
    h,b=re.split(br'end_header\r?\n',path.read_bytes(),maxsplit=1)
    h=h.decode('ascii')
    n=int(re.search(r'element vertex (\d+)',h)[1])
    props=re.findall(r'property (\w+) (\w+)',h.split('element vertex ')[1].split('element ')[0])
    if 'format ascii 1.0' in h:
        names=[k for _,k in props]
        return np.loadtxt(io.BytesIO(b),dtype='f8',max_rows=n,usecols=[names.index(c)for c in 'xyz'])
    if 'format binary_little_endian 1.0' not in h:
        raise ValueError('PLY must use ASCII or little-endian binary')
    d={'double':'<f8','float':'<f4','uchar':'u1','int':'<i4','uint':'<u4','float32':'<f4','float64':'<f8','uint8':'u1'}
    a=np.frombuffer(b,dtype=[(k,d[t])for t,k in props],count=n)
    return np.column_stack([a[c]for c in 'xyz']).astype('f8')
def raster(p):
    # Reproduce the projected sphere footprint exactly at native pixel centers.
    x,y=p[:,:2].T
    mask=np.zeros(XC.shape,bool)
    for a in range(-2,4):
        xx=np.floor(x).astype(int)+a
        for b in range(-2,4):
            yy=np.floor(y).astype(int)+b
            ii=((x-xx)**2+(y-yy)**2<=r*r)&(xx>=0)&(xx<620)&(yy>=0)&(yy<504)
            mask[yy[ii],xx[ii]]=True
    return mask
GT_MASK=raster(project(GT))
# Shared fixed camera. The seam ROI starts to the right of the original arm opening.
SEAM=(XC>=244)&(XC<=356)&(YC>=242)&(YC<=281)
SIDE=(XC>=390)&(XC<=469)&(YC>=62)&(YC<=245)
ARM=(XC>=206)&(XC<=228)&(YC>=216)&(YC<=245)
# In the chair frame u is lateral and w is forward. The front and rear of the backrest
# have different w even when their two-dimensional projections overlap.
u=(GT[:,0]-GT[:,2])/np.sqrt(2)
y=GT[:,1]
w=(GT[:,0]+GT[:,2])/np.sqrt(2)
center=(np.abs(u)<.12)&(y>=-.062)&(y<-.012)
ROIS={'front':center&(w>-.11)&(w<-.037),
      'seat':(np.abs(u)<.15)&(y>=-.085)&(y<-.04)&(w>-.077)&(w<.045),
      'rear':center&(w<=-.11),
      'right':(u>.14)&(u<.24)&(y>.085)&(y<.33)&(w<.04)}
def largest(m):
    lab,n=label(m,structure=np.ones((3,3),int))
    return int(np.bincount(lab.ravel())[1:].max(initial=0))
def assess(name,x):
    if x.ndim!=2 or x.shape[1]!=3 or not np.all(np.isfinite(x)):raise ValueError(name)
    px=project(x)
    mask=raster(px)
    internal=binary_fill_holes(mask)&~mask
    mismatch=GT_MASK&~mask
    edge=mask[:,::-1].argmax(axis=1)[62:176].astype(float)
    edge_jitter=np.sqrt(np.mean((edge-gaussian_filter1d(edge,6))**2))
    out={'name':name,'n':len(x)}
    out.update(seam_white_px=int((mismatch&SEAM).sum()),seam_largest_px=largest(mismatch&SEAM),
        side_hole_px=int((internal&SIDE).sum()),side_largest_px=largest(internal&SIDE),
        side_missing_px=int((mismatch&SIDE).sum()),edge_jitter_px=round(float(edge_jitter),2),
        arm_occluded_pct=round(100*float(mask[ARM].mean()),2))
    gt_d=Tree(x).query(GT)[0]
    for k,a in ROIS.items():
        out[k+'_coverage_pct']=round(100*float((gt_d[a]<=.01*DIAG).mean()),2)
    out['gt_coverage_pct']=round(100*float((gt_d<=.01*DIAG).mean()),2)
    return out
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='*',type=Path)
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--no-baselines',action='store_true')
    a=parser.parse_args()
    rows=[]
    if not a.no_baselines:
        rows.extend(assess(k,REF[k])for k in ['gt','ComPC'])
        rows.append(assess('old',read(BASE/(KEY+'_previous.ply'))))
        rows.append(assess('proposal',read(BASE/(KEY+'_proposal.ply'))))
    for path in a.paths:
        if path.is_dir():path=path/'eval16384.ply'
        rows.append(assess(str(path),read(path)))
    if not rows:parser.error('No data')
    def write(f):
        wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    write(sys.stdout)
    if a.csv:
        with a.csv.open('w',encoding='utf-8-sig',newline='') as f:write(f)
if __name__=='__main__':main()
