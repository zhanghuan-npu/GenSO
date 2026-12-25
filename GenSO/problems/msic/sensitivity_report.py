from .sensitivity import S,ROOT,DATA,CASE,DEFAULT,GRID,config,problem,read,result,tag,jobs
from ...methods.LPBS_v2.individual import Individual
import numpy as np
import csv,json
from zipfile import ZipFile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

VIS=ROOT.parent/'修改'/'可视化'
LABELS=['Population Size','Maximum Generations','Sample Size']

def check(c,r):
    f=result(c,r)
    obj=read(f)
    size,g,n=c
    assert (obj['population_size'],obj['generations'],obj.get('sample_size',100))==c
    assert obj['inventory_coefficient']==-1 and obj['evolution_seed']==2023+r
    stem=f'{CASE.name}_GenSO-z'
    diag=read(f.with_name(f'{stem}_条件均值重构_{r}.json'))
    assert diag['fitting_paths']==n//2
    with ZipFile(f.with_name(f'{stem}_演化_{r}.zip')) as z:
        assert z.testzip() is None and len(z.namelist())==2*(g+1)
        for i in range(g+1):
            pop=json.loads(z.read(f'results_1/pops/population_generation_{i}.json'))
            assert len(pop)==size
        assert min(pop,key=lambda x:x['objective'])==obj['individual']
    p=problem(c)
    policy=Individual.from_json(obj['individual'])
    policy.y_coef=obj['individual']['y_coef']
    train,validation,test=[float(p.costs(policy,x).mean()) for x in (p.train,p.validation,CASE.load('test',DATA))]
    np.testing.assert_allclose([validation,test],[obj['validation'],obj['mean']],rtol=1e-7)
    assert np.isfinite(train)
    return dict(population=size,generations=g,samples=n,run=r,seed=2023+r,fit_cost=train,
                validation_cost=validation,test_cost=test,source=f.relative_to(ROOT).as_posix())

def save(name,rows):
    with (S/name).open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def plot(values,folder):
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.labelsize':15,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.formatter.useoffset':False})
    folder.mkdir(exist_ok=True,parents=True)
    for metric,ylabel,filename in [('fit_cost','In-sample Cost','04_sensitivity_in_sample'),
                                   ('test_cost','Out-of-sample Cost','05_sensitivity_out_of_sample')]:
        fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
        for i,ax in enumerate(axes):
            xx=GRID[i]
            yy=[values[config(i,v)][metric] for v in xx]
            ax.set_axisbelow(True)
            ax.grid(True,color='#d7d7d7',linewidth=.7)
            ax.plot(xx,yy,'o-',color='#225886',lw=1.7,ms=5)
            ax.set_xticks(xx)
            ax.set_xlabel(LABELS[i])
            ax.margins(x=.09,y=.15)
        axes[0].set_ylabel(ylabel)
        for ext in ['png','svg']:
            fig.savefig(folder/(filename+'.'+ext),dpi=320,bbox_inches='tight')
        plt.close(fig)

def main():
    rows=[]
    values={}
    for c in dict.fromkeys([DEFAULT]+[c for c,r in jobs()]):
        runs=[check(c,r) for r in range(1,6)]
        rows.extend(runs)
        info=dict(population=c[0],generations=c[1],samples=c[2])
        for metric in ['fit_cost','validation_cost','test_cost']:
            x=[row[metric] for row in runs]
            info[metric]=np.mean(x)
            info[metric+'_sd']=np.std(x,ddof=1)
        values[c]=info
    assert len(rows)==50 and len(values)==10
    save('逐次结果.csv',rows)
    save('配置汇总.csv',list(values.values()))
    plot(values,VIS)
    lines=['# MSIC 敏感度分析','', 'T = 20，α = 0.75，Inventory + GenSO-z。各点为 5 次独立运行的平均成本，越低越好。三个默认点共用主实验归档中的同一组 5 次结果。','',
           '| 参数 | 参数值 | 拟合成本 | 验证成本 | 测试成本 | 测试均值的跨次标准差 |','|---|---:|---:|---:|---:|---:|']
    for i,xx in enumerate(GRID):
        for v in xx:
            d=values[config(i,v)]
            lines.append(f"| {LABELS[i]} | {v} | {d['fit_cost']:.3f} | {d['validation_cost']:.3f} | {d['test_cost']:.3f} | {d['test_cost_sd']:.3f} |")
    for fn in ['04_sensitivity_in_sample','05_sensitivity_out_of_sample']:
        lines+=['',f'![{fn}](../../修改/可视化/{fn}.png)']
    (S/'结果.md').write_text('\n'.join(lines),encoding='utf8')
