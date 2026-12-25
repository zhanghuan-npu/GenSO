import ablation as m
import sys, subprocess, getpass
b=m.b
W=m.D/'Runs'/'Independent_Init'
X=W/'exchange'
X.mkdir(parents=True,exist_ok=True)
b.WORK=W
b.EXCHANGE=m.LogAPI.exchange=X
m.li.InterfaceAPI=m.LogAPI
def init(a):
    p=m.MSIC(20,a,m.DATA)
    e=m.li.Evolution(None,None,m.MODEL,False,p.basis_prompts)
    prompt=e.get_init_prompt()
    assert prompt==b.read(m.D/'Prompts'/f'full_a{a:.2f}.json')['init']
    return p,e,prompt
def job(a,r):
    path=m.folder('no_evolution_pro',a,r)
    if (path/'result.json').exists():return
    p,e,prompt=init(a)
    m.log=path/'calls'
    m.log.mkdir(exist_ok=True)
    n=0
    desc=''
    while True:
        f=m.log/f'{n:04d}.json'
        if f.exists():
            entry=b.read(f)
            assert entry['user']==prompt
            response=entry['response']
        else:response=e.interface_api.get_response(prompt)
        n+=1
        pair=e._extract(response,expect_description=n==1,expected_function_name='get_feature')
        if pair:
            desc=pair[0] or desc
            x=m.o.Individual([desc],[pair[1]])
            if p.pilot_run(x).basis_error_index is None:break
            prompt=m.fix(pair[1],x.traceback_message)
        else:prompt=m.fix(response,'Expected valid Python matching the signature.')
    p.evaluate_ind(x)
    m.score(p,x,path,calls=n,repairs=n-1,population=1,generations=0,method_label='no_evolution')
def schedule():
    def run(j):
        a,r=j
        with (W/f'{a}_{r}.log').open('ab') as log:
            return subprocess.run([sys.executable,'-B',__file__,str(a),str(r)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
    failed=[]
    with m.ThreadPoolExecutor(6) as pool:
        futures={pool.submit(run,j):j for j in m.jobs}
        for i,f in enumerate(b.cf.as_completed(futures),1):
            if f.result():failed.append(futures[f])
            b.write(W/'status.json',dict(done=i-len(failed),failed=failed))
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    if len(sys.argv)==3:job(float(sys.argv[1]),int(sys.argv[2]))
    else:
        for a in (.25,.5,.75,1.):init(a)
        key=getpass.getpass('DeepSeek key: ').strip()
        status,body=b.relay.request(key,'GET','/v1/models')
        if status!=200 or not any(x['id']==m.MODEL for x in body['data']):sys.exit('Auth failure '+str(status))
        b.schedule=schedule
        b.serve(key)
