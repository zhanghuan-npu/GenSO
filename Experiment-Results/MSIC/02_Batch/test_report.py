from GenSO.problems.msic import finalize as f
from GenSO.problems.msic.batch import jobs
import copy
alljobs=list(jobs())
f.jobs=lambda: (j for j in alljobs if j[0].horizon==20 and (not j[2] or (j[2]==1 and j[1]=='GenSO-z')))
import inspect
src=inspect.getsource(f.collect).replace('assert len(runs)==160 and len(data)==432','assert len(runs)==4 and len(data)==104')
exec(src,f.__dict__)
data,runs=f.collect()
stub={}
for c,m,i in alljobs:
    if i:
        r=copy.copy(data[20,c.alpha,'GenSO-z'][0])
        r.update(T=c.horizon,group=m[-1],run=i)
        stub.setdefault((c.horizon,c.alpha,m),[]).append(r)
    else:stub[c.horizon,c.alpha,m]=data[20,c.alpha,m]
rows=f.summary(stub)
doc=f.MD.read_text(encoding='utf8')
text=f.render(doc,stub,rows)
assert text.count('| Inventory + GenSO |')==8
assert text==f.render(text,stub,rows)
assert len(rows)==32
print('OK, 8 tables, original policies verified')
