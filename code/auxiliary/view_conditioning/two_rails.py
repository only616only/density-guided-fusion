"""Manually specified two-support structure, exploratory Tricycle control ONLY.
Preserve the generated loop, fit two uprights from scan fragments instead of a single shaft.
The hypothesis is hand specified after visual inspection. No reference coordinates or scales read.
"""
from two_view import P,read,sha,write,T,fps,boundary,cap,density,unit
import numpy as np,json
key='redwood_06830'
data=P/'06830_rgb1/inputs'/(key+'.npz')
prior=P/'manual_fit'/'06830_rgb1'/'clouds'/key/'record.json'
spec=json.loads(prior.read_text())
src=P/'combined'/'06830'/'clouds'/key/'native.ply'
dest=P/'two_rails'/'06830_rgb1'/'clouds'/key
v=read(src)
with np.load(data)as a:
    o=a['obs'];x=a[str(spec['selected_seed'])]
np.testing.assert_array_equal(o,v[:len(o)])
h=np.linalg.norm(np.ptp(o,axis=0))/128
W=np.ptp(o[:,0])
# Fit the local transverse reference and the upright tangent from observed rails.
b=np.array(spec['anchor'])
bar=o[(abs(o[:,0]-b[0])<.25*W)&(o[:,2]<b[2]+.15*W)&(abs(o[:,1]-b[1])<.12*W)]
w=unit(np.linalg.eigh(np.cov(bar.T))[1][:,-1])
if w[0]<0:w=-w
d=np.array(spec['scan_direction'])
u=unit(d-w*(d@w))
R=np.stack([w,u,np.cross(w,u)]).T
q=(o-b)@R
# Recover the wide ring from the generated edit in its own shaft frame.
axis=np.array(spec['source_direction'])
y=x-np.array(spec['src'])
t=y@axis
end=t.max()
tip=y[t>.64*end]
c=unit(np.linalg.eigh(np.cov((tip-(tip@axis)[:,None]*axis).T))[1][:,-1])
if c[0]<0:c=-c
grip=y@np.stack([c,axis,np.cross(c,axis)]).T
width=np.ptp(grip[t>.64*end,0])
rim=grip[(abs(grip[:,0])>.36*width)&(t>.64*end)]
join=np.median(rim[:,1])
# Keep actual generated ring including the lower arc, excluding the pole.
at=grip[t>join-.5*width]
s0=np.quantile(at[abs(at[:,0])>.13*width,1],.01)
loop=grip[t>s0]
pivot=np.median(loop[abs(loop[:,1]-join)<2*h,2])
loop[:,2]-=pivot
loop[:,0]-=.5*(loop[:,0].max()+loop[:,0].min())
run=[loop]
tips=[]
for sgn in (-1.,1.):
    a=q[(abs(q[:,2])<.145*W)&(q[:,0]*sgn>.175*W)&(q[:,1]>-.19*W)]
    left=np.quantile(a[:,1],.94)-1.6*h
    center=np.median(a[a[:,1]>left-4*h],0)
    side=loop[(abs(loop[:,1]-join)<h)&(loop[:,0]*sgn>0.)]
    high=np.mean(side,axis=0)
    radius0=.5*np.quantile(np.ptp(np.quantile(a[:,[0,2]],[.04,.96],axis=0),axis=0),.5)
    radius1=np.median(np.linalg.norm((side-high)[:,[0,2]],axis=1))
    # A swept tube from the fitted cross section to the sides of the existing grip.
    az=np.arange(48)*2*np.pi/48
    s=np.linspace(0.,1.,int(np.ceil((join-left)/(.30*h))))[:,None]
    line=(1-s)*center+s*high
    line[:,1]=left+s[:,0]*(join-left)
    radius=(1-s)*radius0+s*radius1
    offsets=np.column_stack((np.cos(az),np.zeros_like(az),np.sin(az)))
    run.append((line[:,None]+radius[:,:,None]*offsets).reshape(-1,3))
    tips.append(dict(axis_base=center.tolist(),ring_joint=high.tolist(),radii=[float(radius0),float(radius1)]))
z=np.vstack(run)@R.T+b
z=z[T(v).query(z)[0]>.37*h]
indices=fps(np.vstack([v[len(o):],z]),32768)
g=np.vstack([v[len(o):],z])[indices]
native=np.vstack([o,g])
mixed=fps(native,16384)
flag=np.r_[np.zeros(len(o),bool),indices>=len(v)-len(o)]
assert len(np.unique(native[mixed],axis=0))==16384
dest.mkdir(exist_ok=False,parents=True)
write(dest/'native.ply',native,np.arange(len(native))>=len(o))
write(dest/'eval16384.ply',native[mixed],mixed>=len(o))
np.savez(dest/'origin.npz',mixed_indices=mixed,n_scan=len(o),part=flag[mixed],part_native=flag)
row=dict(key=key,manual=True,prior='Tricycle rear frame with two uprights, edited grip, hand-specified topology',
         trial_input=sha(data),body=sha(src),axis_fit=sha(prior),code=sha(P/'code/two_rails.py'),
         tips=tips,join=float(join),extent=float(end),frame=R.tolist(),sampled=int(flag[mixed].sum()),
         sha256={p.name:sha(p) for p in dest.iterdir()})
(dest/'record.json').write_text(json.dumps(row,indent=2))
print('two supports',tips,join,'points',row['sampled'])

