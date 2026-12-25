from pathlib import Path
import csv,statistics as st,json,math
from zipfile import ZipFile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
base=Path(__file__).resolve().parent
vis=base.parents[1]/'修改'/'可视化'
grid=[[5,10,15,30],[1,5,10,15],[10,50,100,150]]
default=[15,10,100]
names=['Population Size','Maximum Generations','Sample Size']
groups={}
with (base/'逐次结果.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        key=tuple(int(r[k]) for k in ['population','generations','samples'])
        i=int(r['run'])
        src=base/r['source']
        a=json.loads(src.read_text(encoding='utf8'))
        assert (a['population_size'],a['generations'],a.get('sample_size',100))==key
        assert a['run_id']==i and a['paths']==1000 and a['evolution_seed']==2023+i
        assert math.isclose(a['mean'],float(r['test_cost']),rel_tol=1e-8)
        d=json.loads(src.with_name(f't20_a0.75_GenSO-z_条件均值重构_{i}.json').read_text(encoding='utf8'))
        assert d['fitting_paths']==key[2]//2 and d['source_summary']==src.name
        with ZipFile(src.parent/d['source_evolution']) as z:
            assert z.testzip() is None and len(z.namelist())==2*(key[1]+1)
            assert json.loads(z.read(f'results_1/pops_best/population_generation_{key[1]}.json'))==a['individual']
        groups.setdefault(key,[]).append(r)
summary=[]
for key,runs in groups.items():
    n=10 if key[0] in (5,10,15) and key[1:]==(10,100) else 5
    assert sorted(int(r['run']) for r in runs)==list(range(1,n+1))
    row=dict(population=key[0],generations=key[1],samples=key[2],count=n)
    for k in ['fit_cost','validation_cost','test_cost']:
        x=[float(r[k]) for r in runs]
        row[k]=st.mean(x)
        row[k+'_sd']=st.stdev(x)
    summary.append(row)
assert len(summary)==10 and sum(r['count'] for r in summary)==65
points=[]
lines=['# MSIC 敏感度分析','','Inventory + GenSO-z，T = 20，α = 0.75。默认种群规模 15、最大代数 10、采样量 100。每次改变一个参数。三个默认点共用同一组 10 次运行，去重后共 10 种配置、65 次运行。','',
'每次按验证成本选取末代个体。样本内成本取拟合路径的实际平均总成本，样本外成本取同一批 1,000 条测试路径的平均总成本。表中报告跨次均值及样本外均值的跨次样本标准差。各子图纵轴独立缩放。','',
'| 参数 | 取值 | 次数 | 样本内 | 样本外 | 样本外标准差 |','|---|---:|---:|---:|---:|---:|']
for i,xx in enumerate(grid):
    for x in xx:
        key=default.copy()
        key[i]=x
        r=summary[list(groups).index(tuple(key))]
        points.append(dict(parameter=names[i],value=x,**r))
        bold='**' if key==default else ''
        lines.append(f"| {names[i]} | {x} | {r['count']} | {r['fit_cost']:.3f} | {bold}{r['test_cost']:.3f}{bold} | {r['test_cost_sd']:.3f} |")
for name,rows in [('配置汇总',summary),('绘图数据',points)]:
    with (base/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
font_manager.findfont('Times New Roman',fallback_to_default=False)
plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.labelsize':15,'axes.spines.top':False,'axes.spines.right':False,'axes.formatter.useoffset':False,'svg.fonttype':'path'})
for metric,label,file in [('fit_cost','In-sample Cost','04_sensitivity_in_sample'),('test_cost','Out-of-sample Cost','05_sensitivity_out_of_sample')]:
    fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
    for i,ax in enumerate(axes):
        ax.grid(True,color='#d7d7d7',linewidth=.7)
        ax.set_axisbelow(True)
        ax.plot(grid[i],[r[metric] for r in points if r['parameter']==names[i]],'o-',color='#225886',lw=1.7,ms=5)
        symbol = ('M', 'K', 'S')[i]
        ax.set_xticks(grid[i], [f'{symbol}={x}' for x in grid[i]])
        ax.set_xlabel(names[i])
        ax.margins(x=.09,y=.15)
    axes[0].set_ylabel(label)
    for ext in ['png','svg']:fig.savefig(vis/(file+'.'+ext),dpi=320,bbox_inches='tight')
    plt.close(fig)
    lines+=['',f'![{label}](../../修改/可视化/{file}.png)']
(base/'结果.md').write_text('\n'.join(lines),encoding='utf8')
print([round(r['test_cost'],3) for r in points])
