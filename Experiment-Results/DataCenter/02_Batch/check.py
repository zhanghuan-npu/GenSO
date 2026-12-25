from pathlib import Path
import numpy as np,json,openpyxl
root=Path(__file__).resolve().parents[1]
data=root/'00_Data'
def array(x):
    if isinstance(x,dict): return np.array([array(x[k]) for k in sorted(x,key=int)])
    return x
def replay(sol,D,T):
    x,u,a,y0=[array(sol[k]) for k in ('x','u','a','y0')]
    f,c=[np.loadtxt(data/(k+'.csv'),delimiter=',',skiprows=1,usecols=-1) for k in ('f','c_u')]
    ca=np.loadtxt(data/'c_ij.csv',delimiter=',',skiprows=1,usecols=range(1,11))
    cost=np.full(len(D),x@f+u@c+(a*ca).sum())
    backlog=0
    for t in range(T):
        y=y0[None,:,:,t]
        if t and 'y' in sol:
            y=y+np.einsum('ijh,sh->sij',np.array([[sol['y'][str(i)][str(j)][str(t)][str(h)] for h in range(10)] for i in range(6) for j in range(10)]).reshape(6,10,10),D[:,:,t-1])
        y=np.maximum(y,0)*a
        total=y.sum(2)
        y*=np.divide(u,total,out=np.ones_like(total),where=total>u+1e-7)[:,:,None]
        backlog=np.maximum(0,backlog+D[:,:,t]-y.sum(1))
        cost+=backlog.sum(1)*(5 if t==T-1 else 1)
    return cost
rows=['|T|方法|测试集|Mean|Std|CVaR95|最大绝对误差|','|---|---|---|---|---|---|---|']
for path in sorted(root.glob('01*/T*/*.xlsx')):
    T=int(path.parent.name[-1])
    _,test,m=path.stem.split('_',2)
    sol=json.loads((path.parent/'solutions'/f'{m}_t={T}.json').read_text())
    D=np.load(data/f'd_hat_{test}.npy')
    book=openpyxl.load_workbook(path,read_only=True)
    v=np.array([r[0] for r in book.active.iter_rows(min_row=2,max_row=501,values_only=True)],float)
    book.close()
    assert len(v)==500 and np.isfinite(v).all()
    err=np.max(abs(v-replay(sol,D,T)))
    rows.append(f'|{T}|{m}|{test}|{v.mean():.2f}|{v.std(ddof=1):.2f}|{np.sort(v)[-25:].mean():.2f}|{err:.3g}|')
assert len(rows)==18
(root/'03_Summary/基线核验.md').write_text('\n'.join(rows),encoding='utf8')
print(*rows,sep='\n')

