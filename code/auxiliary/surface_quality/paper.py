"""Publication-style scene tables from the independent verification CSV.

Run with Python + Pillow. By default both images are written beside metrics.csv.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
from math import isfinite
from pathlib import Path
import statistics

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

METHODS = ('ComPC', 'Previous', 'New')
LABELS = ('ComPC', 'Previous', 'Ours')
DATASETS = ('Synthetic', 'Redwood')
METRICS = {
    'UCD': ('UCD (×10⁴) ↓', min, 3),
    'UHD': ('UHD (×10²) ↓', min, 3),
    'F1': ('F1 (%) ↑', max, 2),
    'plane_rms_155': ('Roughness (% D) ↓', min, 3),
    'spacing': ('Spacing (% D) ↓', min, 3),
    'support3_pct_100': ('Support ≥ 3 (%) ↑', max, 2),
}
TABLES = [
    ('Table1_UCD_UHD_F1.png', 'Observed-scan consistency and completion accuracy',
     ('UCD', 'UHD', 'F1'),
     ('UCD and UHD measure how closely each output fits the observed scan. F1 measures agreement in the missing region',
      'at a tolerance of 1% of the reference bounding-box diagonal. Each output contains 16,384 points.')),
    ('Table2_Roughness_Spacing_Support.png', 'Surface quality and point density in the missing region',
     ('plane_rms_155', 'spacing', 'support3_pct_100'),
     ('D denotes the reference bounding-box diagonal. Roughness is the median RMS distance to a local plane fitted',
      'within 1.55% of D using at least six points. Spacing is the median distance to the sixth neighbor. Support is the',
      'fraction of missing reference points with at least three output points within 1% of D. Each output has 16,384 points.')),
]
BLACK = '#101010'
BLUE = '#093FB7'
FONTS = [
    ('/System/Library/Fonts/Supplemental/', ('Times New Roman.ttf','Times New Roman Bold.ttf','Times New Roman Italic.ttf')),
    ('/usr/share/fonts/truetype/liberation2/', ('LiberationSerif-Regular.ttf','LiberationSerif-Bold.ttf','LiberationSerif-Italic.ttf')),
    ('/usr/share/fonts/truetype/liberation/', ('LiberationSerif-Regular.ttf','LiberationSerif-Bold.ttf','LiberationSerif-Italic.ttf')),
    ('C:/Windows/Fonts/', ('times.ttf','timesbd.ttf','timesi.ttf')),
]
FONT = next(([str(Path(d)/p) for p in names] for d,names in FONTS if all((Path(d)/p).is_file() for p in names)), None)
if FONT is None:
    raise FileNotFoundError('Times New Roman or Liberation Serif with regular, bold and italic faces is required.')

@lru_cache(None)
def font(size, style=0):
    return ImageFont.truetype(FONT[style], size=size)


def rows(src):
    with src.open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    if len(records)!=54:
        raise ValueError('Expected 18 scenes × 3 methods')
    panels={dataset:{} for dataset in DATASETS}
    for item in records:
        dataset,scene,method,key=(item[c] for c in ('dataset','scene','variant','key'))
        if item['n']!='16384' or method not in METHODS or not key.startswith(dataset.lower()+'_'):
            raise ValueError(f'Invalid method, point count or key for {key}')
        if key in ('redwood_05117','redwood_05452'):
            assert scene=={'redwood_05117':'Old-Chair','redwood_05452':'Out-Chair'}[key]
        entry=panels[dataset].setdefault(key,dict(scene=scene,scores={}))
        assert entry['scene']==scene and method not in entry['scores']
        scores={m:float(item[m]) for m in METRICS}
        assert all(isfinite(v) and v>=0 for v in scores.values())
        assert scores['F1']<=100 and scores['support3_pct_100']<=100
        entry['scores'][method]=scores
    mean_path=src.with_name('means.csv')
    if mean_path.exists():
        with mean_path.open(encoding='utf-8-sig') as f:
            means={(r['dataset'],r['variant']):r for r in csv.DictReader(f)}
    else:
        means={}
    for dataset,count in zip(DATASETS,(10,8)):
        panel=panels[dataset]
        assert len(panel)==len({r['scene'] for r in panel.values()})==count
        assert all(set(scene['scores'])==set(METHODS) for scene in panel.values())
        averages={v:{metric:statistics.fmean(r['scores'][v][metric] for r in panel.values()) for metric in METRICS} for v in METHODS}
        if means:
            for v in METHODS:
                for metric,x in averages[v].items():
                    if abs(x-float(means[dataset,v][metric]))>1e-10:
                        raise ValueError(f'Average mismatch for {dataset}, {v}, {metric}')
        panel['average']={'scene':'Average','scores':averages}
    return panels


class Paper:
    def __init__(self, panels, metrics, precision, marking):
        self.panels=panels
        self.metrics=metrics
        self.precision=precision
        self.marking=marking
        self.width=3240
        self.image=Image.new('RGB',(self.width,4000),'white')
        self.canvas=ImageDraw.Draw(self.image)
        self.left=90
        self.right=self.width-self.left
        self.group_start=self.left+396
        self.gap=66
        self.group_width=(self.right-self.group_start-2*self.gap)//3
        self.cell=self.group_width/3
        self.seen=[]
        self.data_rows=0
        self.data_values=0
        self.winners=0

    def rule(self,y,w=3,x0=None,x1=None):
        self.canvas.line((self.left if x0 is None else x0,y,self.right if x1 is None else x1,y),fill=BLACK,width=w)

    def text(self,x,y,s,size=62,style=0,fill=BLACK,anchor='ls',maxw=None,under=False):
        f=font(size,style)
        box=self.canvas.textbbox((x,y),s,font=f,anchor=anchor)
        assert box[0]>=40 and box[2]<=self.width-40, (s,box)
        if maxw and (box[2]-box[0])>maxw:
            raise ValueError(f'Column overflow in {s} ({box[2]-box[0]} > {maxw})')
        self.canvas.text((x,y),s,font=f,anchor=anchor,fill=fill)
        if under:
            self.canvas.line((box[0]+1,y+9,box[2]-1,y+9),fill=fill,width=3)
        self.seen.append((s,box))
        return box[2]

    def panel(self,dataset,y):
        start=lambda i: self.group_start+i*(self.group_width+self.gap)
        center=lambda i,j: round(start(i)+(j+.5)*self.cell)
        self.rule(y,6)
        self.text(self.left,y+66,dataset,64,1)
        self.text(self.left,y+145,'Scene',58)
        for i,metric in enumerate(self.metrics):
            x=start(i)
            if metric in ('UCD','UHD'):
                items=[(metric+' (×10',62,0),('4' if metric=='UCD' else '2',41,-23),(') ↓',62,0)]
                width=sum(font(size,1).getlength(s) for s,size,_ in items)
                cur=x+(self.group_width-width)/2
                for part,size,offset in items:
                    self.text(round(cur),y+66+offset,part,size,1)
                    cur+=font(size,1).getlength(part)
            else:
                self.text(x+self.group_width//2,y+66,METRICS[metric][0],62,1,anchor='ms',maxw=self.group_width-8)
            self.rule(y+88,3,x,x+self.group_width)
            for j,label in enumerate(LABELS):
                self.text(center(i,j),y+145,label,56,0,BLUE if j==2 else BLACK,'ms',self.cell-12)
        y+=169
        self.rule(y,4)
        y+=64
        for key,entry in self.panels[dataset].items():
            average = key=='average'
            if average:
                self.rule(y-54,3)
                y+=11
            self.text(self.left,y,entry['scene'],61,1 if average else 0,maxw=375)
            self.data_rows+=1
            for i,metric in enumerate(self.metrics):
                numbers=[entry['scores'][v][metric] for v in METHODS]
                best=METRICS[metric][1](numbers)
                digits=self.precision if self.precision is not None else METRICS[metric][2]
                # Rank the original values before any display rounding.
                for j,x in enumerate(numbers):
                    win=x==best
                    s=f'{x:.{digits}f}'
                    style=int(win and self.marking in ('bold','both'))
                    underline=win and self.marking in ('underline','both')
                    # Align decimal points inside each method column. F1 and
                    # support are aligned on two leading digits, UCD on one.
                    integer=2 if metric in ('F1','support3_pct_100') else 1
                    f=font(62,style)
                    offset=(f.getlength('0'*integer)-f.getlength('.'+'0'*digits))/2
                    left=round(center(i,j)+offset-f.getlength(s.split('.')[0]))
                    end=self.text(left,y,s,62,style,BLUE if j==2 else BLACK,'ls',self.cell-12,under=underline)
                    assert left>=center(i,j)-self.cell/2+3 and end<=center(i,j)+self.cell/2-3, (s,left,center(i,j),end)
                    self.data_values+=1
                    self.winners+=int(win)
            y+=78
        self.rule(y-51,6)
        return y-51

    def draw(self,n,title,notes):
        x=self.text(self.left,111,f'Table {n}.',65,2)
        self.text(x+21,111,title+'.',65,0,maxw=self.right-x-21)
        y=self.panel('Synthetic',161)
        y=self.panel('Redwood',y+98)
        y+=72
        for line in notes:
            self.text(self.left,y,line,52,maxw=self.right-self.left)
            y+=63
        style={'bold':'Bold', 'underline':'Underlined', 'both':'Bold, underlined'}[self.marking]
        self.text(self.left,y,style+' values rank first before rounding. Previous and Ours denote the earlier and revised methods.',52,maxw=self.right-self.left)
        assert self.data_rows==20 and self.data_values==180 and self.winners>=60
        assert y<3900
        return self.image.crop((0,0,self.width,y+65))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('metrics',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--marking',choices=('bold','underline','both'),default='both')
    ap.add_argument('--precision',choices=(2,3),type=int,help='Override default three decimals for distances and two for percentages.')
    ap.add_argument('--preview',action='store_true',help='Also create smaller proofs.')
    opt=ap.parse_args()
    panels=rows(opt.metrics)
    out=opt.out or opt.metrics.parent
    out.mkdir(parents=True,exist_ok=True)
    for n,(name,title,metrics,notes) in enumerate(TABLES,1):
        table=Paper(panels,metrics,opt.precision,opt.marking)
        im=table.draw(n,title,notes)
        meta=PngImagePlugin.PngInfo()
        meta.add_text('Title',title)
        meta.add_text('Metrics SHA-256',hashlib.sha256(opt.metrics.read_bytes()).hexdigest())
        meta.add_text('Ranking','Original values before rounding, three methods per group')
        path=out/name
        im.save(path,dpi=(450,450),pnginfo=meta)
        with Image.open(path) as check:
            check.verify()
        print(path,im.size,table.data_values,'cells',table.winners,'best values')
        if opt.preview:
            im.thumbnail((1320,1320),Image.Resampling.LANCZOS)
            im.save(out/('preview_'+name))

if __name__=='__main__':
    main()
