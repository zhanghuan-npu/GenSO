import independent as t
import ablation as m
from collections import Counter
c=Counter()
for a,r in m.jobs:
    p,e,prompt=t.init(a)
    path=m.folder('no_evolution_pro',a,r)
    o=m.b.read(path/'result.json')
    calls=[m.b.read(f) for f in sorted((path/'calls').glob('*.json'))]
    assert calls[0]['user']==prompt and all(not q['system'] and q['model']==m.MODEL for q in calls)
    assert len(calls)==o['calls']==1+o['repairs'] and all('Correct only syntax' in q['user'] for q in calls[1:])
    x=m.o.Individual.from_json(o['individual'])
    assert x.H==1 and e._extract(calls[-1]['response'],expect_description=len(calls)==1,expected_function_name='get_feature')[1]==x.basis_codes[0]
    x.y_coef=o['individual']['y_coef']
    test=p.costs(x,p.case.load('test',m.DATA))
    val=p.costs(x,p.validation)
    m.np.testing.assert_allclose([test.mean(),test.std(ddof=1),val.mean()],[o['mean'],o['std'],o['validation']],rtol=1e-7)
    c[len(calls)]+=1
print(c)
print('verified')
