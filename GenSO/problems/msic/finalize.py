"""Validate the complete archive before replacing the MSIC research tables."""
import csv
import math
from pathlib import Path
import shutil
import statistics as stats
import time
from zipfile import ZipFile

import numpy as np
from .batch import ROOT,WORK,DATA,read,complete,jobs,path
from .archive import update_index,BENCHMARKS,RUNS
from .training_case import ALPHAS,SETTINGS,cases
from .msic import MSIC
from ...methods.LPBS_v2.individual import Individual

MD=ROOT/'03_Summary/20261129_MSIC库存数值研究.md'
REPORT=ROOT/'03_Summary'
NAMES={'z':'可观测历史噪音和需求','d':'仅观测历史需求'}
SCOPES=('all','last_generation','selected')


def collect():
    data={}
    runs=[]
    for job in jobs():
        case,m,i=job
        f=path(job)
        if not complete(job):raise ValueError(f'Incomplete {f}')
        record=read(f)
        if not all(math.isfinite(record[k]) for k in ['mean','std']):raise ValueError(f)
        key=(case.horizon,case.alpha,m)
        if not i:
            data[key]=record
            continue
        group=m[-1]
        p=MSIC(case.horizon,case.alpha,DATA,demand_only=group=='d')
        assert record['feature_inputs']==list(p.basis_prompts.get_func_inputs())
        assert record['inventory_coefficient']==-1 and record['run_id']==i
        assert record['evolution_seed']==2023+i and record['population_size']==20 and record['generations']==10
        diag=read(f.with_name(f'{case.name}_{m}_条件均值重构_{i}.json'))
        zfile=f.with_name(f'{case.name}_{m}_演化_{i}.zip')
        assert diag['source_summary']==f.name and diag['source_evolution']==zfile.name
        with ZipFile(zfile) as z:
            import json
            assert len(z.namelist())==22
            prev=float('inf')
            for j in range(11):
                tail=f'population_generation_{j}.json'
                pop=json.loads(z.read('results_1/pops/'+tail))
                best=json.loads(z.read('results_1/pops_best/'+tail))
                assert len(pop)==20 and min(e['objective'] for e in pop)==best['objective']<=prev
                prev=best['objective']
            assert best==record['individual']
        policy=Individual.from_json(best)
        policy.y_coef=best['y_coef']
        vals=p.costs(policy,case.load('test',DATA))
        np.testing.assert_allclose([vals.mean(),vals.std(ddof=1),p.costs(policy,p.validation).mean()],
            [record['mean'],record['std'],record['validation']],rtol=1e-7)
        row=dict(T=case.horizon,alpha=case.alpha,group=group,run=i,seed=record['evolution_seed'],
                 mean=record['mean'],path_sd=record['std'],validation=record['validation'])
        for label in SCOPES:
            for metric in ('rmse','r2'):
                value=diag['subsets'][label][metric]
                assert math.isfinite(value)
                row[label+'_'+metric]=value
        runs.append(row)
        data.setdefault(key,[]).append(row)
    assert len(runs)==160 and len(data)==432
    return data,runs


def summary(data):
    rows=[]
    for key,items in list(data.items()):
        if not isinstance(items,list):continue
        assert [x['run'] for x in items]==list(RUNS)
        row=dict(T=key[0],alpha=key[1],group=key[2][-1],n=5,
                 run_sd=stats.stdev(x['mean'] for x in items))
        for k in list(items[0])[5:]:
            row[k]=stats.mean(x[k] for x in items)
        data[key]=row
        rows.append(row)
    assert len(rows)==32
    return sorted(rows,key=lambda r:(r['T'],r['alpha'],r['group']))


def display(x):
    return f'{x:.6f}' if abs(x)>=1e-6 else f'{x:.3g}'


def render(doc,data,rows):
    methods=r"""### 3.4 Inventory + GenSO 订货规则

两种信息组都用 LPBS v2 搜索基函数。令 $H_t=(z_{<t},d_{<t})$ 表示历史噪音和需求均可观测的情形，令 $H_t=d_{<t}$ 表示仅观测历史需求的情形。两组均已知实际期初净库存 $x_t$，其反馈系数固定为 $-1$。令 $R_t$ 表示截距与基函数的线性组合，则

$$
R_t=q_{t0}+\sum_k q_{tk}\phi_{tk}(H_t),\qquad
q_t^{\mathrm{act}}=\min\{Q,[R_t-x_t]^+\}.
$$

提示词给出库存反馈公式和拟合方法。前 5 条拟合路径作为示例，z 组提供历史需求与噪音，d 组只提供需求。特征还可使用期数和名义需求均值。执行时按实际订货量更新库存。

"""
    start=doc.index('### 3.4 ')
    fit_start=doc.index('给定基函数后，沿用第 3.1 节',start)
    fit_end=doc.index('验证与测试按实际订货量递推净库存并计算成本。',fit_start)+len('验证与测试按实际订货量递推净库存并计算成本。')
    setup=doc[doc.index('## 4. 训练数据'):doc.index('### 4.2 ')].replace('DDO、DDM、BSP、SAA','DDO、DDM、SAA')
    lines=[doc[:start]+methods+doc[fit_start:fit_end]+'\n\n'+setup.rstrip(),'',
           '### 4.2 样本外结果','',
           '每种基准策略运行 1 次。每个信息组、周期和 α 组合独立运行 Inventory + GenSO 5 次，种子依次为 2024 至 2028，均不注入初始个体。每次按验证成本选取末代最优个体，再在相同的 1,000 条独立测试路径上计算总成本。','',
           '各表报告平均成本（路径样本标准差）。Inventory + GenSO 对每次运行的两项统计量分别取 5 次算术平均，跨次波动另表列出。粗体表示按表中精度并列的最低平均成本，z 组排除蓝色参照 DDO-v。','']
    for h in SETTINGS:
        for g,title in NAMES.items():
            methods=['DDO-v','DDM-v'] if g=='z' else ['DDO-d','DDM-d']
            methods+=[m for m in BENCHMARKS if m.startswith(('SAA','DRO')) and m.endswith('-'+g)]
            if g=='z':methods+=['OR-SRP','OR-LRP','OR-TLRP']
            methods+=['GenSO-'+g]
            lines.extend([f'#### T = {h}，{title}（{g}）','',
                '| 策略 | α = 0.25 | α = 0.50 | α = 0.75 | α = 1.00 |','| --- | ---: | ---: | ---: | ---: |'])
            for m in methods:
                name='Inventory + GenSO' if m.startswith('GenSO') else m
                parts=[name]
                for a in ALPHAS:
                    row=data[h,a,m]
                    best=min(round(data[h,a,x]['mean'],3) for x in methods if x!='DDO-v')
                    sd=row['path_sd'] if 'path_sd' in row else row['std']
                    cell=f"{row['mean']:.3f}（{sd:.3f}）"
                    if m!='DDO-v' and round(row['mean'],3)==best:cell='**'+cell+'**'
                    parts.append(cell)
                if m=='DDO-v':parts=[f'<span style="color: #0969da">{x}</span>' for x in parts]
                lines.append('| '+' | '.join(parts)+' |')
            lines.append('')
    lines+=['#### Inventory + GenSO 的跨次波动','',
            '下表为 5 次样本外平均成本之间的样本标准差。','',
            '| T | 信息组 | α = 0.25 | α = 0.50 | α = 0.75 | α = 1.00 |','| ---: | --- | ---: | ---: | ---: | ---: |']
    for h in SETTINGS:
        for g in NAMES:
            vals=[f"{data[h,a,'GenSO-'+g]['run_sd']:.3f}" for a in ALPHAS]
            lines.append(f'| {h} | {g} | '+' | '.join(vals)+' |')
    lines+=['','#### GenSO 特征对需求条件均值的重构','',
            '每个特征用 50 条拟合路径逐期进行仿射校准，再用 1,000 条测试路径的第 2 至第 T 期计算 RMSE 和 R²。每次运行分别在三个范围内选取 RMSE 最小的单个特征，表中报告相应指标的 5 次平均值。重构仅用于事后分析。','']
    for metric,label in [('rmse','最低 RMSE 的平均值'),('r2','最高 R² 的平均值')]:
        lines+=['**'+label+'**','','| T | 信息组 | α | 各代归档特征 | 第 10 代全种群 | 最终选中个体 |','| ---: | --- | ---: | ---: | ---: | ---: |']
        for r in rows:
            lines.append(f"| {r['T']} | {r['group']} | {r['alpha']:.2f} | "+' | '.join(display(r[s+'_'+metric]) for s in SCOPES)+' |')
        lines.append('')
    lines+=['[逐次结果](./GenSO_160次.csv) · [分组统计](./GenSO_32组.csv)','',
            '## 附录 A. Wasserstein 半径选择','','下表对应 DRO-WASS-1-z。','',
            '| T | α | 粗选半径 | 最终半径 | 交叉验证平均成本 |','| --- | --- | --- | --- | --- |']
    for c in cases(SETTINGS):
        w=data[c.horizon,c.alpha,'DRO-WASS-1-z']
        radius=w['radius']
        cv=min(w['cv_cost'].items(),key=lambda pair:abs(float(pair[0])-radius))
        assert math.isclose(float(cv[0]),radius)
        lines.append(f"| {c.horizon} | {c.alpha:.2f} | {w['coarse_radius']:g} | {radius:g} | {cv[1]:.4f} |")
    lines+=['',doc[doc.index('## 参考'):]]
    return '\n'.join(lines)


def main():
    data,runs=collect()
    rows=summary(data)
    doc=MD.read_text(encoding='utf-8-sig')
    output=render(doc,data,rows)
    assert output.count('| Inventory + GenSO |')==8
    REPORT.mkdir(exist_ok=True)
    for name,records in [('GenSO_160次',runs),('GenSO_32组',rows)]:
        f=REPORT/(name+'.csv')
        with f.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    backup=ROOT/'Backup'/MD.name
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():shutil.copy2(MD,backup)
    (REPORT/MD.name).write_text(output.replace('./','./'),encoding='utf8')
    tmp=MD.with_suffix('.msic.pending')
    tmp.write_text(output,encoding='utf8')
    for attempt in range(120):
        try:
            tmp.replace(MD)
            break
        except PermissionError:
            if attempt==119:raise
            time.sleep(30)
    update_index(ROOT)
    print('Verified 400 benchmarks and 160 inventory runs. Updated',MD,flush=True)


if __name__=='__main__':main()
