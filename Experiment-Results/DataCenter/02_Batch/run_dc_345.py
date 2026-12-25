import sys,time,json,subprocess,copy,types
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / 'GenSO' / 'run.py').is_file())))
T=int(sys.argv[1])
base=root/'01_Main'/f'T{T:02}'/'GenSO'/'P15_G10'
def run(out):
    import numpy as np
    from GenSO.numerical_features import ExperimentAPI,compile_numerical_feature as compile_feature
    from GenSO.methods.LPBS_v2 import llm_interface
    from GenSO.methods.LPBS_v2.ec_interface import InterfaceEC
    from GenSO.problems.dc import dc
    from GenSO.utils.getParas import Paras
    from GenSO.eoh import EVOL
    ExperimentAPI.exchange=root/'02_Batch'/'api_dc15_run345'
    llm_interface.InterfaceAPI=ExperimentAPI
    dc.compile_basis=compile_feature
    orig=dc.TrainingCases.__init__
    def init(self):
        orig(self)
        self.p.T=T
        self.p.S={2:20,8:5}[T]
    dc.TrainingCases.__init__=init
    setup=InterfaceEC.__init__
    engine=None
    def bind(self,*a):
        nonlocal engine
        engine=self
        setup(self,*a)
    InterfaceEC.__init__=bind
    evaluate=dc.DCV2.evaluate_ind
    def recover(self,individual):
        for attempt in range(12):
            try:return evaluate(self,individual)
            except (TypeError,ValueError,IndexError,ZeroDivisionError,OverflowError,AttributeError) as e:
                print('Evaluation error',str(e)[:150])
                for idx,code in enumerate(individual.basis_codes):
                    q=self.exp_settings.p
                    try:
                        f=compile_feature(code)
                        for D in list(q.d_hat[:q.S])+list(q.d_hat[100:200]):
                            for t in range(1,T):
                                for i in range(q.I):
                                    for j in range(q.J):
                                        float(f(i,j,t,q.ca,T,D[:,:t]))
                    except Exception as err:
                        individual.basis_error_index=idx
                        individual.traceback_message=str(err)
                        individual=engine.llm.repair(individual) if not attempt else engine.llm.new_individual()
                        while individual is None:individual=engine.llm.new_individual()
                        break
                else:raise
        raise RuntimeError('Repair failed')
    dc.DCV2.evaluate_ind=recover
    params=Paras()
    params.set_paras(method='lpbs_v2',problem='dc',llm_api_endpoint='api.deepseek.com',llm_api_key=None,llm_model='deepseek-v4-pro',ec_pop_size=15,ec_n_pop=10,exp_output_path=out)
    EVOL(params).run_multiple(1)
    p=dc.TrainingCases().p
    best=out/'results_1'/'pops_best'
    history=[json.loads((best/f'population_generation_{i}.json').read_text(encoding='utf8')) for i in range(11)]
    b=history[-1]
    (out/'selected.json').write_text(json.dumps(b,indent=2))
    features=[compile_feature(c) for c in b['basis_codes']]
    def get_features(i,j,t,ca,T,D):
        return [float(f(i,j,t,ca,T,D[:,:t])) for f in features] if t else []
    alg=types.SimpleNamespace(get_features=get_features)
    def flat(obj,keys=()):
        for k,v in obj.items():
            key=keys+(int(k),)
            if isinstance(v,dict):yield from flat(v,key)
            else:yield (key[0] if len(key)==1 else key),v
    sol={k:dict(flat(v)) for k,v in b['y_coef'].items() if k!='obj'}
    def costs(D):
        result=[]
        q=copy.copy(p)
        for a in range(0,len(D),100):
            q.d_hat=np.concatenate((p.d_hat[:100],D[a:a+100]))
            result.extend(dc.Evaluator.decision_rule_evaluation(alg,sol,q))
        return np.array(result)
    v=costs(p.d_hat[100:200])
    r=dict(T=T,S=p.S,population=15,generations=10,model='deepseek-v4-pro',H=b['H'],fitness=b['objective'],replay=v.mean()+2*v.std(),history=[x['objective'] for x in history])
    for name,D in [('Alibaba',p.d_hat_test),('Azure',np.load(p.processed_dir/'d_hat_azur.npy'))]:
        a=costs(D)
        np.savetxt(out/(name+'.csv'),np.column_stack([np.arange(1,len(a)+1),a]),delimiter=',',fmt=['%d','%.16g'],header='path,cost',comments='')
        r[name]=dict(n=len(a),mean=a.mean(),std=a.std(ddof=1),cvar95=np.sort(a)[-25:].mean())
    (out/'evaluation.json').write_text(json.dumps(r,indent=2))
if len(sys.argv)>2:
    run(Path(sys.argv[2]))
    sys.exit()
for n in range(3,6):
    official=base/f'run_{n:02}'
    def log(*args):
        line=' '.join(map(str,[datetime.now().isoformat(timespec='seconds'),T,n,*args]))
        print(line,flush=True)
        with (base/f'run{n:02}_monitor.log').open('a',encoding='utf8') as f:print(line,file=f)
    while not (official/'evaluation.json').exists():
        d=base/datetime.now().strftime(f'attempt_{n:02}_%Y%m%d_%H%M%S')
        d.mkdir()
        with (d/'progress.log').open('w',encoding='utf8') as f:
            proc=subprocess.Popen([sys.executable,'-u','-X','utf8',__file__,str(T),str(d)],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            last=time.time()
            g=-1
            log(d.name,'started',proc.pid)
            while proc.poll() is None:
                for i in range(g+1,11):
                    path=d/'results_1'/'pops_best'/f'population_generation_{i}.json'
                    try:score=json.loads(path.read_text(encoding='utf8'))['objective']
                    except (ValueError,OSError):break
                    g=i
                    last=path.stat().st_mtime
                    log('generation',i,score)
                if time.time()-last>=7200:
                    log('2h timeout',proc.pid)
                    proc.terminate()
                    proc.wait()
                    break
                try:proc.wait(timeout=max(.1,min(10,7200-(time.time()-last))))
                except subprocess.TimeoutExpired:pass
        if proc.returncode==0 and (d/'evaluation.json').is_file():
            d.rename(official)
            log('success',json.loads((official/'evaluation.json').read_text())['fitness'])
            break
        log('incomplete',proc.returncode,(d/'progress.log').read_text(encoding='utf8')[-350:])
        (base/'incomplete').mkdir(exist_ok=True)
        d.rename(base/'incomplete'/d.name)
        time.sleep(10)
