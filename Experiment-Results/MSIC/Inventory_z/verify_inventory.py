from inventory import *
from zipfile import ZipFile
for a in [.25,.5,.75,1.]:
    path=DATA.parent/'01_Main'/f'T20_a{a:.2f}'
    name=f't20_a{a:.2f}_GenSO-z'
    saved=json.loads((path/(name+'_1.json')).read_text(encoding='utf8'))
    assert saved['order_fit']=='inventory_truncated_lp'
    with ZipFile(path/(name+'_演化_1.zip')) as z:
        assert len(z.namelist())==22 and z.testzip() is None
        assert json.loads(z.read('results_1/pops_best/population_generation_10.json'))==saved['individual']
    p=MSIC(20,a,DATA)
    policy=Individual.from_json(saved['individual'])
    policy.y_coef=saved['individual']['y_coef']
    costs=p.costs(policy,p.case.load('test',DATA))
    np.testing.assert_allclose([costs.mean(),costs.std(ddof=1),p.costs(policy,p.validation).mean()],
        [saved['mean'],saved['std'],saved['validation']],rtol=1e-9)
    print(a,len(costs),costs.mean(),costs.std(ddof=1))

