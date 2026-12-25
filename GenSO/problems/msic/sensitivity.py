"""Run the nine one-factor changes with a shared archived control."""
from . import batch as b
from .batch import ROOT,DATA,BASE,read,write,sys,subprocess,time,cf,datetime,Path
import numpy as np
import json
from .msic import MSIC
from .prompts import BasisPrompts
from .training_case import Case
from .archive import scenario

CASE=Case(20,.75)
S=ROOT/'04_Sensitivity'
S.mkdir(exist_ok=True)
W=S/'Runs'
W.mkdir(exist_ok=True)
MODULE='GenSO.problems.msic.sensitivity'
b.PY=[sys.executable,'-B','-u','-m',MODULE]
b.WORK=W
b.EXCHANGE=W/'exchange'
b.EXCHANGE.mkdir(exist_ok=True)
DEFAULT=(20,10,100)
GRID=((10,15,20,30),(1,5,10,15),(10,50,100,150))
def config(axis,value):
    x=list(DEFAULT)
    x[axis]=value
    return tuple(x)
def tag(c):return 'P%d_G%d_N%d'%c
def directory(c):return ROOT if c==DEFAULT else S/tag(c)
def result(c,r):return scenario(directory(c),CASE)/f'{CASE.name}_GenSO-z_{r}.json'
def jobs():
    return [(config(i,v),r) for r in range(1,6) for i,values in enumerate(GRID) for v in values if v!=DEFAULT[i]]

class Sample(MSIC):
    def __init__(self,*args,n,**kwargs):
        super().__init__(*args,**kwargs)
        # Keep fit and validation nested, with disjoint origins.
        fit,val=self.train,self.validation
        if n==150:
            extra=np.random.default_rng(20261218).uniform(-12,12,(50,20))
            fit=np.vstack([fit,extra[:25]])
            val=np.vstack([val,extra[25:]])
        self.train,self.validation=fit[:n//2],val[:n//2]
        self.train.flags.writeable=self.validation.flags.writeable=False
        p=self.basis_prompts=BasisPrompts(self.case,self.train)
        desc=p.get_problem_description().replace('50 paths',f'{n//2} paths').replace('50 independent',f'{n//2} independent')
        p.get_problem_description=lambda:desc

def problem(c):
    return Sample(20,.75,DATA,n=c[2])

def run(c,r):
    from . import out_of_sample as o
    from functools import partial
    size,g,n=c
    o.MSIC=partial(Sample,n=n)
    o.run((20,.75,False,DATA,directory(c),b.EXCHANGE,size,g,r))
    f=result(c,r)
    a=read(f)
    a.update(sample_size=n,fit_paths=n//2,validation_paths=n//2)
    write(f,a)

def schedule():
    from collections import Counter
    pending=[j for j in jobs() if not result(*j).exists()]
    active={}
    failures=Counter()
    retry={}
    def status(state):
        write(W/'状态.json',dict(time=datetime.now().isoformat(),state=state,done=45-len(pending)-len(active),
            total=45,reused=5,active=list(active.values()),retries=sum(failures.values())))
    def worker(c,r):
        with (W/f'{tag(c)}_{r}.log').open('ab') as log:
            return subprocess.run(b.PY+['worker',*map(str,(*c,r))],cwd=BASE,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,timeout=7200).returncode
    with cf.ThreadPoolExecutor(6) as pool:
        while pending or active:
            for f in list(active):
                if f.done():
                    j=active.pop(f)
                    if f.exception() or f.result()!=0:
                        failures[j]+=1
                        pending.append(j)
                        retry[j]=time.time()+min(900,15*2**min(failures[j],6))
                        print('Retry',j,flush=True)
            for j in pending.copy():
                if len(active)>=6:break
                if retry.get(j,0)<=time.time():
                    pending.remove(j)
                    active[pool.submit(worker,*j)]=j
            status('running')
            if active:cf.wait(active,timeout=30,return_when=cf.FIRST_COMPLETED)
            elif pending:time.sleep(15)
    status('validating')
    subprocess.run(b.PY+['report'],cwd=BASE,stdin=subprocess.DEVNULL,check=True)
    status('complete')

if __name__=='__main__':
    b.schedule=schedule
    args=sys.argv[1:]
    if not args:b.launch()
    elif args[0]=='serve':b.serve(sys.stdin.buffer.readline().decode().strip())
    elif args[0]=='worker':run(tuple(map(int,args[1:4])),int(args[4]))
    elif args[0]=='report':
        from .sensitivity_report import main
        main()
    elif args[0]=='check':
        assert len(set(jobs()))==45
        for n in GRID[2]:
            p=problem((20,10,n))
            print(n,len(p.train),len(p.validation),p.basis_prompts.get_problem_description().split('over ')[1][:80])
        for r in range(1,6):assert read(result(DEFAULT,r))['inventory_coefficient']==-1
