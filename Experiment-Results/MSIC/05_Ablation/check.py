import ablation as m
from tempfile import TemporaryDirectory
from pathlib import Path
import itertools
with TemporaryDirectory(dir=m.D) as tmp:
    m.D=Path(tmp)
    seq=itertools.count()
    def fake(self,user_prompt,system_prompt=None,temperature=1.0):
        assert not any(s in user_prompt.lower() for s in ('inventory','demand','conditional','noise','order adjustment','path 1'))
        i=next(seq)
        if i==0:return 'def get_feature(:'
        return '{Compute a scalar.}\ndef get_feature(t,z,d,mu):\n    return float(d[-1] ** '+str(1+i/500)+') if t else 0.0'
    m.ExperimentAPI.get_response=fake
    m.worker('no_both',.25,1)
    assert m.b.read(m.folder('no_both',.25,1)/'result.json')['repairs']==1
    m.worker('no_PD',.25,1)
    obj=m.b.read(m.folder('no_PD',.25,1)/'result.json')
    assert obj['population_size']==15 and obj['generations']==10 and obj['prompt']==m.interface+m.output_prompt
    print('PASS',obj['calls'])

