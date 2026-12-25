import ablation as m
import numpy as np
from GenSO.problems.msic import inventory
for a in (.25,.50,.75,1.):
    p=m.MSIC(20,a,m.DATA)
    dst=m.folder('no_BF',a,1)/'result.json'
    empty=lambda z:np.empty((*z.shape,0))
    B=np.array(m.b.read(dst)['individual']['y_coef']) if dst.exists() else inventory.feedback_fit(p.case,p.train,empty(p.train))
    def evaluate(z):
        d=p.case.demands(z)
        x=np.zeros(len(z))
        q=np.empty_like(d)
        for t in range(20):
            q[:,t]=np.clip(B[t,0]-x,0,260)
            x+=q[:,t]-d[:,t]
        costs=p.case.path_costs(q,d)
        np.testing.assert_allclose(costs,inventory.costs(p.case,z,B,empty(z)))
        return costs
    val=evaluate(p.validation).mean()
    y=evaluate(p.case.load('test',m.DATA))
    assert (len(p.train),len(p.validation),len(y),B.shape)==(50,50,1000,(20,1))
    if not dst.exists():
        m.b.write(dst,dict(method='no_BF',T=20,alpha=a,run=1,fit=50,validation_paths=50,test=1000,calls=0,inventory_coefficient=-1,validation=val,mean=y.mean(),std=y.std(ddof=1),individual=dict(H=0,basis_codes=[],descriptions=[],y_coef=B.tolist(),objective=val)))
    np.testing.assert_allclose(m.b.read(dst)['mean'],y.mean())
    print(a,y.mean(),y.std(ddof=1))
