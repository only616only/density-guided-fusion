from prepare import *
from surface import sparse
import csv
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
def summary(rows):
    results=[]
    for group in dict.fromkeys((r['dataset'],r['protocol'],r['method']) for r in rows):
        d,p,m=group
        subset=[r for r in rows if (r['dataset'],r['protocol'],r['method'])==group]
        assert len(set(r['key'] for r in subset))==len(subset)
        row=dict(dataset=d,protocol=p,method=m,n=len(subset))
        for k in subset[0]:
            if k not in ('key','method','protocol','dataset') and all(k in r for r in subset):
                row[k]=float(np.mean([r[k] for r in subset]))
        results.append(row)
    return results
def collect():
    prior=ROOT/'output/筛选机制_固定配额与多候选_20261214'
    def from_csv(filename):
        records=[]
        for r in csv.DictReader((prior/filename).open(encoding='utf-8-sig')):
            records.append({k:(v if k in ('key','method','protocol','dataset','variation') else float(v)) for k,v in r.items() if v!=''})
        return records
    rows=from_csv('全部对照.csv')
    alt=from_csv('替代候选_同物体验证.csv')
    assert len(rows)==17*24*3 and all(r['key']!='synthetic_ogre' for r in rows)
    for key in ['synthetic_ogre']:
        for folder in ('comparisons','rebalance','surface/main','patches/main'):
            base=TMP/folder/key
            for row in read(base/'scores.json'):
                if row['method']=='protect_broad':continue
                row['dataset']=key.split('_')[0].capitalize()
                f=base/(row['method']+'.npz')
                if f.is_file() and row['protocol']=='mixed':
                    with np.load(f) as z:row.update(sparse(z['ev'],z['is_new'],float(np.load(CACHE/(key+'.npz'))['h'])))
                rows.append(row)
    return rows,alt
def fmt(r,k):return round(r[k],7)
if __name__=='__main__':
    rows,alt=collect()
    sm=summary(rows);alt_sm=summary([dict((k,v) for k,v in r.items() if k!='variation') for r in alt])
    assert len(rows)==len(KEYS)*24*3 and len(alt)==48
    save(OUT/'全部对照.csv',rows)
    save(OUT/'数据集均值.csv',sm)
    save(OUT/'替代候选_同物体验证.csv',alt)
    save(OUT/'替代候选均值.csv',alt_sm)
    names={'redwood_05117':'Old-Chair','redwood_05452':'Out-Chair','redwood_06127':'Vase','redwood_06145':'Table','redwood_06188':'Vespa','redwood_06830':'Tricycle','redwood_07306':'Off-Can','redwood_09639':'Exe-Chair'}
    compact=[]
    for key in sorted(KEYS,key=lambda k:(not k.startswith('synthetic'),k)):
        vals={(r['method'],r['protocol']):r for r in rows if r['key']==key}
        row={'数据集':key.split('_')[0].capitalize(),'场景':names.get(key,key.split('_')[1]),'样本编号':key}
        for p,lab in [('mixed','原采样'),('fixed','固定配额')]:
            for fld,label in [('coverage','缺失区覆盖率 %'),('inlier','新增点命中完整表面 %'),('missing_F','缺失区 F %'),('seam_p95','接缝 P95 距离 %'),('UCD_x10000','UCD ×10000'),('UHD_x100','UHD ×100'),('observed_fps','保留观测点数')]:
                for m,mlabel in [('paper','当前论文'),('single','单候选回补'),('patch','多候选连片回补')]:
                    row[lab+' | '+label+' | '+mlabel]=fmt(vals[m,p],fld)
                row[lab+' | '+label+' | 多候选减当前论文']=round(vals['patch',p][fld]-vals['paper',p][fld],7)
        row['采样前替换点数']=int((np.load(OUT/'clouds'/key/'origin.npz')['added_roles']!=42).sum())
        row['输入到参考的 P95 距离 %']=fmt(vals['patch','mixed'],'scan_to_gt_p95_pct')
        compact.append(row)
    save(OUT/'18场景对比.csv',compact)
    for r in sm+alt_sm:
        if r['method'] in ('paper','single','patch','default','protect_novel') and r['protocol'] in ('mixed','fixed'):
            print(r['dataset'],r['method'],r['protocol'],*(f"{r[s]:.4f}" for s in ('UCD_x10000','UHD_x100','coverage','inlier','missing_F','seam_p95','coverage05','coverage2','observed_fps','sparse_pct') if s in r))
