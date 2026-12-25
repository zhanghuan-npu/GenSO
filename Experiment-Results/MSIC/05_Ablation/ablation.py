from pathlib import Path
import sys, random, csv, statistics, difflib, json, zipfile, hashlib
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / 'GenSO' / 'run.py').is_file())))
from GenSO.problems.msic import batch as b, out_of_sample as o
from GenSO.methods.LPBS_v2 import llm_interface as li
from GenSO.problems.msic.msic import MSIC
from GenSO.problems.msic.archive import scenario
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
DATA=ROOT/'00_Data'
MODEL='deepseek-v4-pro'
assert b.relay.MODEL==MODEL
jobs=[(a,r) for a in (.25,.5,.75,1.) for r in range(1,6)]
def folder(v,a,r):
    path=D/v/f'T20_a{a:.2f}'/str(r)
    path.mkdir(parents=True,exist_ok=True)
    return path
def score(p,x,path,**extra):
    costs=p.costs(x,p.case.load('test',DATA))
    val=p.costs(x,p.validation).mean()
    np.testing.assert_allclose(val,x.fitness,rtol=1e-7)
    assert len(costs)==1000 and len(p.train)==len(p.validation)==50
    b.write(path/'result.json',dict(model=MODEL,alpha=p.case.alpha,T=20,run=int(path.name),
        method=path.parents[1].name,fit=50,validation_paths=50,test=1000,
        validation=float(val),mean=float(costs.mean()),std=float(costs.std(ddof=1)),
        individual=x.print_as_json(),**extra))
def report():
    rows=[]; agg=[]
    for v in ['no_evolution','no_PD','no_both','no_BF']:
        n=1 if v=='no_BF' else 5
        for a in (.25,.5,.75,1.):
            vals=[]
            for r in range(1,n+1):
                f=folder('no_evolution_pro' if v=='no_evolution' else v,a,r)/'result.json'
                if not f.exists():continue
                obj=b.read(f)
                vals.append(obj['mean'])
                rows.append([v,a,r,obj['mean'],obj['std'],obj['validation'],obj.get('index_zero_based',''),obj.get('calls',0)])
            if len(vals)==n:agg.append([v,a,n,statistics.mean(vals),statistics.stdev(vals) if n>1 else ''])
    for name,header,data in [('逐次结果','method alpha run mean test_std validation index0 calls',rows),('汇总','method alpha n mean run_std',agg)]:
        with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(data)
    print(agg)
from GenSO.methods.LPBS_v2.prompts.initial_prompts import output_prompt
from GenSO.methods.LPBS_v2 import lpbs
from GenSO.numerical_features import ExperimentAPI
from concurrent.futures import ThreadPoolExecutor
import subprocess, os
W=D/'Runs'
X=W/'exchange'
X.mkdir(parents=True,exist_ok=True)
b.WORK=W
b.EXCHANGE=X
sig='def get_feature(t: int, z: np.ndarray, d: np.ndarray, mu: float) -> float:'
interface=('Implement this Python function.\n'+sig+'\n'
           't is a nonnegative integer. z and d are read-only 1D float arrays of length t, empty at t=0. '
           'mu is a float. Return one finite float using only these arguments. np and math are available.\n')
bare=interface+'Return only the Python function.'
class Neutral(li.Evolution):
    def get_init_prompt(self):
        return interface+output_prompt
    def get_seq_init_prompt(self,descriptions):
        return interface+'Implement a different function from those described below.\n'+'\n'.join(descriptions)+'\n'+output_prompt
    def get_mutation_prompt(self,x,i):
        return (interface+'Mutate the selected function with the lowest aggregate absolute coefficient. '
                'Replace it with a meaningfully different function.\n'+x.descriptions[i]+'\n'+x.basis_codes[i]+'\n'+output_prompt)
    def get_repair_prompt(self,x):
        return fix(x.basis_codes[x.basis_error_index],x.traceback_message)
def fix(code,error):
    return bare+'\nCorrect only syntax or interface errors. Preserve the computation.\n'+error+'\n'+code
def prompts():
    d=D/'Prompts'
    d.mkdir(exist_ok=True)
    li.InterfaceAPI=ExperimentAPI
    for a in (.25,.5,.75,1.):
        p=MSIC(20,a,DATA)
        old,new=[cls(None,None,MODEL,False,p.basis_prompts) for cls in [li.Evolution,Neutral]]
        x=o.Individual(['<description>'],['<code>'])
        x.basis_error_index=0;x.traceback_message='<error>'
        def parts(e):return dict(init=e.get_init_prompt(),seq=e.get_seq_init_prompt(x.descriptions),
            mutation=e.get_mutation_prompt(x,0),repair=e.get_repair_prompt(x))
        origin=parts(old)
        b.write(d/f'full_a{a:.2f}.json',origin)
        for v,content in [('no_PD',parts(new)),('no_both',dict(init=bare,repair=fix('<code>','<error>')))]:
            b.write(d/(v+'.json'),content)
            diff=''.join(''.join(difflib.unified_diff((origin[k]+'\n').splitlines(True),(s+'\n').splitlines(True),
                        fromfile='full/'+k,tofile=v+'/'+k)) for k,s in content.items())
            (d/f'{v}_a{a:.2f}.diff').write_text(diff,encoding='utf8')
class LogAPI(ExperimentAPI):
    exchange=X
    def get_response(self,user_prompt,system_prompt=None,temperature=1.0):
        n=len(list(log.glob('*.json')))
        f=log/f'{n:04d}.json'
        obj=dict(user=user_prompt,system=system_prompt,temperature=temperature,model=MODEL)
        b.write(f,obj)
        response=super().get_response(user_prompt,system_prompt,temperature)
        b.write(f,dict(obj,response=response))
        return response
def worker(v,a,r):
    global log
    path=folder(v,a,r)
    if (path/'result.json').exists():return
    log=path/'calls';log.mkdir(exist_ok=True)
    p=MSIC(20,a,DATA)
    li.InterfaceAPI=LogAPI
    if v=='no_both':
        e=Neutral(None,None,MODEL,False,p.basis_prompts)
        prompt=bare
        n=0
        while True:
            f=log/f'{n:04d}.json'
            if f.exists():
                entry=b.read(f)
                assert entry['user']==prompt
                response=entry['response']
            else:response=e.interface_api.get_response(prompt)
            n+=1
            pair=e._extract(response,expected_function_name='get_feature')
            if pair:
                x=o.Individual([''],[pair[1]])
                if p.pilot_run(x).basis_error_index is None:break
                prompt=fix(pair[1],x.traceback_message)
            else:prompt=fix(response,'Expected a valid Python definition matching the signature.')
        p.evaluate_ind(x)
        score(p,x,path,calls=n,repairs=n-1,population=1,generations=0)
    else:
        lpbs.Evolution=li.Evolution=Neutral
        o.ExperimentAPI=LogAPI
        o.run((20,a,False,DATA,path,X,15,10,r))
        src=scenario(path,p.case)/f'{p.case.name}_GenSO-z_{r}.json'
        obj=b.read(src)
        obj.update(method=v,calls=len(list(log.glob('*.json'))),fit=50,validation_paths=50)
        b.write(path/'result.json',obj)
def schedule():
    def run(j):
        v,a,r=j
        with (W/f'{v}_{a}_{r}.log').open('ab') as stream:
            return subprocess.run([sys.executable,'-B','-u',__file__,'worker',v,str(a),str(r)],
                stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
    todo=[(v,a,r) for v in ['no_both','no_PD'] for a,r in jobs if not (folder(v,a,r)/'result.json').exists()]
    failed=[]
    with ThreadPoolExecutor(6) as pool:
        futures={pool.submit(run,j):j for j in todo}
        for f in b.cf.as_completed(futures):
            if f.result():failed.append(futures[f])
            report()
            b.write(W/'status.json',dict(total=40,done=40-len(todo)+sum(t.done() for t in futures)-len(failed),failed=failed))
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    args=sys.argv[1:]
    if not args:
        prompts()
        b.schedule=schedule
        key=b.getpass.getpass('DeepSeek API key (hidden): ').strip()
        if not key:sys.exit('No key entered')
        status,body=b.relay.request(key,'GET','/v1/models')
        if status!=200 or not any(m['id']==MODEL for m in body['data']):sys.exit('Authentication failed')
        b.serve(key)
    elif args[0]=='worker':worker(args[1],float(args[2]),int(args[3]))
    elif args[0]=='prepare':
        prompts()
        # Historical draws are excluded from the current study.
        report()

