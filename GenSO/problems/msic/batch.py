"""Unattended MSIC batch. Start from the repository root with python -m GenSO.problems.msic.batch."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var]='1'
import concurrent.futures as cf
from datetime import datetime
import getpass
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile
from .archive import ROOT, BENCHMARKS, RUNS, scenario, update_index
from .training_case import Case, SETTINGS, cases
from ... import experiment_relay as relay

BASE = Path(__file__).resolve().parents[3]
WORK = ROOT/'02_Batch'
WORK.mkdir(exist_ok=True)
DATA = ROOT/'00_Data'
MODULE='GenSO.problems.msic.batch'
PY=[sys.executable,'-B','-u','-m',MODULE]
CONTROL=WORK/'状态.json'
LOG=WORK/'logs'
LOG.mkdir(exist_ok=True)
EXCHANGE=WORK/'exchange'
EXCHANGE.mkdir(exist_ok=True)

def write(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def jobs():
    for r in RUNS:
        for c in cases(SETTINGS):
            for g in 'zd':
                yield c, 'GenSO-'+g, r
    for c in cases(SETTINGS):
        for m in BENCHMARKS:
            yield c,m,0

def stem(job):
    c,m,r=job
    return f'{c.name}_{m}'+(f'_{r}' if r else '')

def path(job):
    return scenario(ROOT,job[0])/(stem(job)+'.json')

def complete(job):
    c,m,r=job
    f=path(job)
    if not f.exists():return False
    obj=read(f)
    if obj['paths']!=1000 or obj['alpha']!=c.alpha or obj['horizon']!=c.horizon:
        raise ValueError(f)
    if r:
        if obj.get('order_fit')!='inventory_truncated_lp':
            return False
        prefix=f'{c.name}_{m}'
        for suffix in (f'演化_{r}.zip',f'条件均值重构_{r}.json'):
            if not (f.parent/f'{prefix}_{suffix}').is_file():
                raise ValueError('Missing companion: '+str(f))
    return True

def prepare():
    import shutil
    backup=ROOT/'历史备份'/'原GenSO-d'
    for c in cases([20]):
        job=(c,'GenSO-d',1)
        f=path(job)
        if not f.exists() or complete(job):continue
        assert read(f)['order_fit']=='truncated_lp'
        dst=backup/f.parent.name
        dst.mkdir(parents=True,exist_ok=True)
        parts=[f.with_name(f'{c.name}_GenSO-d_{s}') for s in ('演化_1.zip','条件均值重构_1.json','1.json')]
        for part in parts:
            if part.exists():
                if (dst/part.name).exists():raise FileExistsError(part)
                part.rename(dst/part.name)
            else: assert (dst/part.name).exists()
    update_index(ROOT)

def execute(h,a,m,r,attempt):
    import numpy as np
    c=Case(h,a)
    job=(c,m,r)
    if complete(job):return
    if r:
        from .out_of_sample import run
        run((h,a,False,DATA,ROOT,EXCHANGE,20,10,r),demand_only=m.endswith('-d'))
    else:
        sys.path.insert(0,str(BASE/'MSIC-demo'))
        from experiment import evaluate
        import gurobipy as gp
        gp.setParam('OutputFlag',0)
        if attempt:
            gp.setParam('NumericFocus',min(attempt,3))
        if m.startswith(('DRO-MV','DRO-PCM','OR-')):
            from models import moment_dro,see_sim
            from functools import partial
            module=see_sim if m.startswith('OR-') else moment_dro
            module.solve=partial(module.solve,time_limit=min(240*2**attempt,3600))
        start=time.monotonic()
        cost,detail=evaluate(c,m,c.load('train',DATA),c.load('test',DATA))
        assert len(cost)==1000 and np.isfinite(cost).all()
        write(path(job),dict(horizon=h,alpha=a,method=m,paths=len(cost),seconds=time.monotonic()-start,
                             mean=float(cost.mean()),std=float(cost.std(ddof=1)),**detail))
    assert complete(job)

def worker(job,attempt):
    c,m,r=job
    args=PY+['worker',str(c.horizon),str(c.alpha),m,str(r),str(attempt)]
    with (LOG/(stem(job)+'.log')).open('ab') as log:
        return subprocess.run(args,cwd=BASE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              timeout=7200 if r else 28800).returncode

def schedule():
    from collections import Counter
    prepare()
    pending=[j for j in jobs() if not complete(j)]
    attempts=Counter()
    retry={}
    active={}
    last=0
    def status(state):
        left=pending+list(active.values())
        write(CONTROL,dict(state=state,pid=os.getpid(),time=datetime.now().isoformat(timespec='seconds'),
              GenSO_done=160-sum(bool(j[2]) for j in left),GenSO_total=160,
              benchmark_done=400-sum(not j[2] for j in left),benchmark_total=400,
              active=[stem(j) for j in active.values()],retry_count=sum(attempts.values()),
              waiting=[stem(j) for j in pending if retry.get(j,0)>time.time()]))
    with cf.ThreadPoolExecutor(6) as pool:
        while pending or active:
            for f in list(active):
                if not f.done():continue
                j=active.pop(f)
                try:
                    if f.result()==0 and complete(j):continue
                except Exception:
                    traceback.print_exc()
                attempts[j]+=1
                retry[j]=time.time()+min(900,15*2**min(6,attempts[j]))
                pending.append(j)
                print(datetime.now(),stem(j),'retry',attempts[j],flush=True)
            while len(active)<6:
                ready=[j for j in pending if retry.get(j,0)<=time.time()]
                gs=[j for j in ready if j[2]]
                bs=[j for j in ready if not j[2]]
                b=sum(not j[2] for j in active.values())
                # Reserve one slot for benchmarks. Avoid concurrent large Wasserstein LPs.
                if any('WASS' in j[1] or j[1]=='DDO-v' for j in active.values()):
                    bs=[j for j in bs if 'WASS' not in j[1] and j[1]!='DDO-v']
                if bs and (not b or not gs):j=bs[0]
                elif gs:j=gs[0]
                else:break
                pending.remove(j)
                active[pool.submit(worker,j,attempts[j])]=j
            if time.time()-last>30 or not active:
                update_index(ROOT)
                status('running')
                last=time.time()
            if active:cf.wait(active,timeout=15,return_when=cf.FIRST_COMPLETED)
            elif pending:time.sleep(15)
    update_index(ROOT)
    status('validating')
    subprocess.run([sys.executable,'-B','-u','-m','GenSO.problems.msic.finalize'],cwd=BASE,
                   stdin=subprocess.DEVNULL,check=True)
    status('complete')

def serve(key):
    import ctypes,msvcrt
    lock=(WORK/'batch.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    # Prevent idle sleep during this job only. User-initiated sleep still works.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    print(datetime.now(),'manager',os.getpid(),flush=True)
    seen=set(EXCHANGE.glob('*.request'))
    with cf.ThreadPoolExecutor(7) as network:
        scheduler=network.submit(schedule)
        responses=set()
        while not scheduler.done():
            for f in list(responses):
                if f.done():
                    responses.remove(f)
                    if f.exception():print('relay error',type(f.exception()).__name__)
            for source in EXCHANGE.glob('*.request'):
                if source not in seen:
                    seen.add(source)
                    responses.add(network.submit(relay.complete,key,source))
            time.sleep(.25)
        scheduler.result()
    print(datetime.now(),'complete')

def launch():
    key=getpass.getpass('DeepSeek API key: ').strip()
    status,body=relay.request(key,'GET','/v1/models')
    if status!=200 or not any(m['id']==relay.MODEL for m in body['data']):
        raise SystemExit(f'Authentication failed {status}')
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP
    with (WORK/'manager.log').open('ab') as out:
        p=subprocess.Popen(PY+['serve'],cwd=BASE,stdin=subprocess.PIPE,stdout=out,stderr=out,
                           creationflags=flags,close_fds=True)
        p.stdin.write(key.encode()+b'\n')
        p.stdin.close()
    time.sleep(5)
    if p.poll() is not None:raise SystemExit('See manager.log')
    print('Manager PID',p.pid)

if __name__=='__main__':
    args=sys.argv[1:]
    if not args:launch()
    elif args[0]=='serve':serve(sys.stdin.buffer.readline().decode().strip())
    elif args[0]=='worker':execute(int(args[1]),float(args[2]),args[3],int(args[4]),int(args[5]))
    elif args[0]=='plan':
        pending=[j for j in jobs() if not complete(j)]
        print('GenSO',sum(bool(j[2]) for j in pending),'benchmark',sum(not j[2] for j in pending))
