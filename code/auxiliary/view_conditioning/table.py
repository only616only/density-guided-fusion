"""Two-panel, camera-ready table from the final checked rows."""
from pathlib import Path
import csv,statistics
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parents[1]
with (O/'metrics/scenes.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
assert len(rows)==3 and all(r['both_strict']=='True' for r in rows)
fields=[k for k in rows[0] if k not in ['key','dataset','scene','both_strict']]
for r in rows:
    for k in fields:r[k]=float(r[k])
avg={k:statistics.mean(z[k] for z in rows) for k in fields}
avg['scene']='Mean'
samples=rows+[avg]
fdir=Path('/System/Library/Fonts/Supplemental')
def font(s,b=False):
    f=fdir/('Times New Roman'+(' Bold' if b else '')+'.ttf')
    return ImageFont.truetype(str(f)if f.exists() else ('DejaVuSerif-Bold.ttf' if b else 'DejaVuSerif.ttf'),s)
W,H=2930,1630
pad=68;labelw=355
p=Image.new('RGB',(W,H),'white')
d=ImageDraw.Draw(p)
ink='#162637';accent='#165893';muted='#394E62';hair='#7C91A4'
def tex(x,y,s,pt=46,strong=False,col=ink,left=False,maxw=0):
    f=font(pt,strong)
    if maxw:
        while d.textlength(s,font=f)>maxw:
            pt-=1;f=font(pt,strong)
        assert pt>25,s
    if '⁴' in s or '²' in s:
        a,b=s.replace('²','⁴').split('⁴')
        power='4' if '⁴' in s else '2'
        e=font(round(pt*.68),strong)
        segments=[(a,f,0),(power,e,-pt*.37),(b,f,0)]
        widths=[d.textlength(t,font=z) for t,z,y0 in segments]
        at=x-sum(widths)*.5
        for (t,z,y0),width in zip(segments,widths):
            d.text((round(at),round(y+y0+pt*.27)),t,font=z,anchor='ls',fill=col)
            at+=width
        return
    box=d.textbbox((0,0),s,font=f)
    dx=box[0] if left else (box[0]+box[2])/2
    dy=(box[1]+box[3])/2
    d.text((round(x-dx),round(y-dy)),s,font=f,fill=col)
def line(y,w=3,c=ink,x=pad,right=W-pad):d.line((x,y,right,y),fill=c,width=w)
def heading(y,first,cols,labels):
    width=(W-2*pad-labelw)/len(cols)
    line(y,5)
    tex(pad+20,y+80,first,48,True,left=True)
    for i,c in enumerate(cols):
        x=pad+labelw+width*i
        tex(x+width/2,y+41,c,48,True,maxw=width-26)
        line(y+81,2,hair,round(x+18),round(x+width-18))
        for j,q in enumerate(labels):
            tex(x+width*(j+.5)/2,y+122,q,43,False,accent if q=='Ours' else ink,maxw=width/2-10)
    line(y+164,3)
    return width
tex(pad,64,'(a)  Scan fidelity on three development scenes',55,True,left=True)
width=heading(127,'Method',[x['scene'] for x in samples],['UCD (×10⁴) ↓','UHD (×10²) ↓'])
methods=['PoinTr','GenPC','ComPC','Ours']
for r,m in enumerate(methods):
    y=333+85*r
    if m=='Ours':line(y-40,2,hair)
    clr=accent if m=='Ours' else ink
    tex(pad+20,y,m,48,m=='Ours',clr,True)
    for j,data in enumerate(samples):
        for a,key in enumerate(['UCD','UHD']):
            val=data[m+'_'+key]
            tex(pad+labelw+width*(j+(a+.5)*.5),y,f'{val:.4f}',48,val==min(data[l+'_'+key]for l in methods),clr)
line(633,5)
tex(pad,728,'(b)  Completion quality at 16,384 points',55,True,left=True)
cols=[('Missing F1 ↑','F1',2),('Seam coverage ↑','seam',2),('Largest gap ↓','missing_largest_pct',2),('Plane RMS ↓','plane_rms_155',4),('Sparse points ↓','sparse_pct_155',4)]
width=heading(794,'Object',[x[0]for x in cols],['ComPC','Ours'])
for r,data in enumerate(samples):
    y=1001+r*84
    if r==3:line(y-40,2,hair)
    tex(pad+20,y,data['scene'],46,r==3,ink,True,labelw-26)
    for j,(_,key,n) in enumerate(cols):
        vals=[data[m+'_'+key] for m in ('ComPC','Ours')]
        best=(max if j<2 else min)(vals)
        for a,v in enumerate(vals):
            tex(pad+labelw+width*(j+(a+.5)*.5),y,f'{v:.{n}f}',45,v==best,accent if a else ink,maxw=width/2-6)
line(1299,5)
notes=[
    'All entries in (b) are percentages. Bold indicates the best value per comparison. The mean gives each object equal weight.',
    'F1 and seam coverage use a tolerance of 1% of the reference bounding-box diagonal D. The largest gap is the largest connected set',
    'of missed samples as a share of the missing region. Plane RMS is the median local plane residual as a percentage of D.',
    'Sparse points have fewer than six neighbors, counting the point itself, within 1.55% of D. Both local measures use the predicted missing region.',
    'PoinTr and GenPC use archived scores. ComPC is recomputed from archived clouds. Ours uses two views of the same input scan.'
]
for j,t in enumerate(notes):tex(pad+1,1358+54*j,t,40,False,muted,True,W-2*pad-12)
p.save(O/'figures/metrics.png',dpi=(300,300))
p.thumbnail((1420,1024),Image.Resampling.LANCZOS);p.save(O/'figures/metrics_preview.png')

