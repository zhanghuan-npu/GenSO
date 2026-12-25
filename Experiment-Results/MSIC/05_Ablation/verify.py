import ablation as m
import zipfile, json, random, hashlib
import numpy as np
from collections import Counter
stats=Counter()
for a,r in m.jobs:
    p=m.MSIC(20,a,m.DATA)
    for v in ['no_evolution','no_both','no_PD']:
        path=m.folder('no_evolution_pro' if v=='no_evolution' else v,a,r)
        assert (path/'result.json').exists()
        obj=m.b.read(path/'result.json')
        assert obj['model']==m.MODEL and obj['alpha']==a
        x=m.o.Individual.from_json(obj['individual'])
        x.y_coef=obj['individual']['y_coef']
        test=p.costs(x,p.case.load('test',m.DATA))
        val=p.costs(x,p.validation)
        np.testing.assert_allclose([np.mean(test),np.std(test,ddof=1),np.mean(val)],[obj['mean'],obj['std'],obj['validation']],rtol=1e-7)
        if v=='no_evolution':
            import independent
            assert m.b.read(path/'calls'/'0000.json')['user']==independent.init(a)[2]
            assert obj['calls']==1 and x.H==1
        else:
            calls=[m.b.read(f) for f in sorted((path/'calls').glob('*.json'))]
            assert len(calls)==obj['calls']
            assert all(c['model']==m.MODEL and not c['system'] and c['response'] and c['user'].startswith(m.interface) for c in calls)
            if v=='no_both':
                assert calls[0]['user']==m.bare and all('Correct only syntax' in c['user'] for c in calls[1:])
            else:
                assert calls[0]['user']==obj['prompt']==m.interface+m.output_prompt
                with zipfile.ZipFile(next(path.rglob('*.zip'))) as z:
                    for i in range(11):
                        pop=json.loads(z.read(f'results_1/pops/population_generation_{i}.json'))
                        assert len(pop)==15
                    assert min(t['objective'] for t in pop)==obj['validation']
        stats[v]+=1
print(stats)
