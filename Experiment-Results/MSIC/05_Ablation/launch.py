import ablation as m
import sys, subprocess, getpass
if __name__=='__main__':
    if len(sys.argv)>1:
        m.b.schedule=m.schedule
        m.b.serve(sys.stdin.buffer.readline().decode().strip())
    else:
        key=getpass.getpass('DeepSeek key: ').strip()
        status,body=m.b.relay.request(key,'GET','/v1/models')
        if status!=200 or not any(x['id']==m.MODEL for x in body['data']):sys.exit('Auth failure '+str(status))
        with (m.W/'manager.log').open('ab') as out:
            p=subprocess.Popen([sys.executable,'-B','-u',__file__,'serve'],stdin=subprocess.PIPE,stdout=out,stderr=out,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
            p.stdin.write(key.encode()+b'\n')
            p.stdin.close()
            print('PID',p.pid)
