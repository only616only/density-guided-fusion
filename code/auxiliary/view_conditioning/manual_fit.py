"""Exploratory Tricycle only: rigidly fit an existing RGB-generated push handle to the partial scan.
Requires a manually edited image and the upright, rear-facing spin convention of this scan.
No template, GT point, GT dimension, ground truth transformation or metric is used.
This is a diagnostic control, not a step in the common method.
"""
from pathlib import Path
from two_view import P,read,fps,unit,write,sha
from scipy.spatial import cKDTree as T
from scipy.spatial.transform import Rotation
import numpy as np
import json

key="redwood_06830"
src=P/"06830_rgb1"/"inputs"/(key+'.npz')
base=P/'combined/06830/clouds'/key/'native.ply'
dst=P/'manual_fit/06830_rgb1/clouds'/key
a=np.load(src)
obs=a['obs']
W,H,_=np.ptp(obs,axis=0)
top=obs[:,1].max()
h=np.linalg.norm(np.ptp(obs,axis=0))/128
center=(obs[:,0].max()+obs[:,0].min())/2
rear=obs[(obs[:,1]>top-.44*H)&(obs[:,2]<0)]
# Estimate the direction of the two uprights separately, allowing unequal visible heights.
fits=[]
for sign in [1.,-1.]:
    side=rear[(rear[:,0]-center)*sign>W*.17]
    mids=[];upper=side[:,1].max()
    for y in np.linspace(upper-.28*H,upper-.035*H,12):
        run=side[np.abs(side[:,1]-y)<.014*H]
        if len(run)>10:mids.append(np.median(run,axis=0))
    assert len(mids)>6
    mid=np.array(mids)
    slope,intercept=np.polyfit(mid[:,1],mid,1)
    fits.append((slope,intercept))
# Find the actual crown of the scanned central bar. It determines the attachment point.
left,right=fits
D=unit((left[0]+right[0])*.5)
xc=np.mean([s[0]*top+b[0] for s,b in fits])
bar=rear[np.abs(rear[:,0]-xc)<.065*W]
ybar=np.quantile(bar[:,1],.985)
p=bar[bar[:,1]>ybar-1.6*h]
mount=np.array([xc,ybar-.5*h,np.median(p[:,2])])
# Select the least trimmed residual of the 4 registered RGB edit candidates against the scan.
qs=[a[str(i)] for i in range(42,46)]
e=[np.sqrt(np.mean(np.minimum(T(q).query(obs)[0]/h,4)**2)) for q in qs]
j=int(np.argmin(e));q=qs[j]
# Isolate the tall component by following its central shaft above the scan.
ymax=q[:,1].max()
shaft=q[(q[:,1]>top+.04*(ymax-top))&(q[:,1]<top+.5*(ymax-top))]
slope,origin=np.polyfit(shaft[:,1],shaft,1)
axis=unit(slope)
source=slope*mount[1]+origin
angular=np.linalg.norm(np.cross(D,axis))
angle=np.arctan2(angular,axis@D)
R=Rotation.from_rotvec(unit(np.cross(axis,D))*angle).as_matrix()
d=np.linalg.norm((q-source)-((q-source)@axis)[:,None]*axis,axis=1)
keep=(q[:,1]>=mount[1])&((q[:,1]>top+.05*(ymax-top))|(d<np.percentile(d[(q[:,1]>top+2*h)&(q[:,1]<top+.4*(ymax-top))],99)*1.15))
handle=(q[keep]-source)@R.T+mount
# No changes to the input scan or to the shape/length of the registered handle.
V=read(base)
np.testing.assert_array_equal(V[:len(obs)],obs)
handle=handle[T(V).query(handle)[0]>.44*h]
pts=np.vstack([V[len(obs):],handle])
sel=fps(pts,32768)
y=np.vstack([obs,pts[sel]])
i=fps(y,16384)
origin_flag=np.r_[np.zeros(len(obs),bool),sel>=len(V)-len(obs)]
assert len(np.unique(y[i],axis=0))==16384
dst.mkdir(parents=True,exist_ok=False)
write(dst/'native.ply',y,np.arange(len(y))>=len(obs))
write(dst/'eval16384.ply',y[i],i>=len(obs))
np.savez(dst/'origin.npz',mixed_indices=i,n_scan=len(obs),native_edit=origin_flag,eval_edit=origin_flag[i])
log=dict(key=key,manual=True,manual_prior='upright tricycle, negative Z at back, two side rails and a center mount',
     input_sha256=sha(src),body_sha256=sha(base),code_sha256=sha(Path(__file__)),
     slopes=[r[0].tolist() for r in fits],source_direction=axis.tolist(),scan_direction=D.tolist(),
     rotation_deg=float(np.degrees(angle)),rotation=R.tolist(),src=source.tolist(),anchor=mount.tolist(),
     selected_seed=j+42,fit=np.array(e).tolist(),proposed=len(handle),final=int(origin_flag[i].sum()),
     sha256={z.name:sha(z) for z in dst.iterdir()})
(dst/'record.json').write_text(json.dumps(log,indent=2))
print('scan',D,'generated',axis,'tilt',np.degrees(angle),'attachment',mount,'counts',log['proposed'],log['final'])
