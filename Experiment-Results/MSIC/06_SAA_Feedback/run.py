import sys,json,csv
from pathlib import Path
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / 'GenSO' / 'run.py').is_file())))
from GenSO.problems.msic import inventory,saa
from GenSO.problems.msic.training_case import Case,ALPHAS,ORDER_COST,HOLDING,LIMIT
out=Path(__file__).resolve().parent
root=out.parent
data=root/'00_Data'
def read(f):return json.loads(f.read_text(encoding='utf8'))
rows=[]
for a in ALPHAS:
    c=Case(20,a)
    z=c.load('train',data)
    test=c.load('test',data)
    assert z.shape==(100,20) and test.shape==(1000,20)
    d=c.demands(test)
    base=root/'01_Main'/f'T20_a{a:.2f}'
    def old(k):return read(base/f'{c.name}_{k}.json')
    ref=old('SAA-3-z')
    f=out/f'{c.name}_SAA_stock.json'
    B=np.array(read(f)['coefficients']) if f.exists() else inventory.feedback_fit(c,z,saa.shock_features(z))
    def evaluate(b,feedback):
        q=np.zeros_like(d)
        x=np.zeros_like(d)
        for t in range(20):
            prev=x[:,t-1] if t else 0
            q[:,t]=np.clip(b[t,0]+test[:,:t]@b[t,1:t+1]-feedback*prev,0,LIMIT)
            x[:,t]=prev+q[:,t]-d[:,t]
        parts=np.stack([ORDER_COST*q.sum(1),HOLDING*np.maximum(x,0).sum(1),np.maximum(-x,0)@c.backlog],axis=1)
        cost=parts.sum(1)
        actual=(inventory if feedback else saa).costs(c,test,b,saa.shock_features(test))
        np.testing.assert_allclose(cost,actual,atol=1e-7)
        return dict(mean=cost.mean(),std=cost.std(ddof=1),order=parts[:,0].mean(),holding=parts[:,1].mean(),backlog=parts[:,2].mean(),terminal_backlog=np.maximum(-x[:,-1],0).mean()*c.backlog[-1]),cost
    orig,y=evaluate(np.array(ref['coefficients']),0)
    np.testing.assert_allclose(orig['mean'],ref['mean'])
    new,w=evaluate(B,1)
    if not f.exists():f.write_text(json.dumps(dict(alpha=a,T=20,train=100,test=1000,inventory_coefficient=-1,coefficients=B.tolist(),original=orig,new=new,paired_se=(y-w).std(ddof=1)/np.sqrt(1000)),indent=2))
    row={k:old(k)['mean'] for k in ['DDO-v','DDM-v','SAA-3-z','DRO-MV-3-z','DRO-PCM-3-z','DRO-WASS-3-z','OR-SRP','OR-LRP','OR-TLRP']}
    row['GenSO']=np.mean([old(f'GenSO-z_{i}')['mean'] for i in range(1,6)])
    for obj in csv.DictReader((root/'05_Ablation'/'汇总.csv').open(encoding='utf-8-sig')):
        if float(obj['alpha'])==a:row[obj['method']]=float(obj['mean'])
    row['SAA_stock']=new['mean']
    rows.append(row)
    print(a,[[round(float(v),3) for v in m.values()] for m in [orig,new]],round((y-w).std(ddof=1)/np.sqrt(1000),3),flush=True)
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    writer=csv.writer(fp);writer.writerow(['method',*ALPHAS])
    for k in rows[0]:
        vals=[row[k] for row in rows]
        writer.writerow([k,*vals]);print(k,*[round(x,2) for x in vals])
