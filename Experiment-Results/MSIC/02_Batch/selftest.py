from GenSO.problems.msic import out_of_sample as o
from GenSO.problems.msic.batch import *
import numpy as np
from tempfile import TemporaryDirectory
for c in cases([20]):
    obj=read(path((c,'GenSO-z',1)))
    p=o.MSIC(20,c.alpha,DATA)
    assert p.basis_prompts.get_problem_description() in obj['prompt']
    ind=o.Individual.from_json(obj['individual'])
    ind.y_coef=obj['individual']['y_coef']
    np.testing.assert_allclose(p.costs(ind,c.load('test',DATA)).mean(),obj['mean'])
print('4 archived z policies verified')
class Local(o.ExperimentAPI):
    def get_response(self,user_prompt,**kwargs):
        assert '-X_{it}' in user_prompt
        assert not only or ', z=' not in user_prompt and 'z_i' not in user_prompt
        return '{Demand}\n'+p.basis_prompts.get_func_example()
o.ExperimentAPI=Local
for only in [False,True]:
    p=o.MSIC(5,.25,DATA,demand_only=only)
    with TemporaryDirectory() as d:
        args=(5,.25,False,DATA,Path(d),Path(d),4,2,1)
        orig=o.CheckpointLPBS._save_generation
        def crash(self,population,generation,output):
            best=orig(self,population,generation,output)
            if generation==1:raise InterruptedError()
            return best
        o.CheckpointLPBS._save_generation=crash
        try:o.run(args,only)
        except InterruptedError:pass
        finally:o.CheckpointLPBS._save_generation=orig
        o.run(args,only)
        assert len(list(Path(d).rglob('rng_*.json')))==3
print('offline resume passed')
