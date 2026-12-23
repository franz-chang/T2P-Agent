import os,sys,subprocess,time,json,socket,fcntl,urllib.request
from pathlib import Path
w=Path(os.environ['W'])
def health():
    try:
        with urllib.request.urlopen('http://127.0.0.1:19014/health', timeout=8) as resp:
            h=json.load(resp)['datasets']['ml1m']
        return 'bert4rec' in h['available_models'] and h['dataset_dir']==os.environ['ML1M_DATASET_DIR']
    except Exception:return False
def ensure():
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as lock:
        for _ in range(180):
            try:
                lock.bind('\0t2p.dual9b.'+str(os.getuid())+'.websim')
                break
            except OSError:
                time.sleep(2)
        else:raise RuntimeError('Timeout waiting for WebSim initialization')
        if health():return
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',19014))==0:raise RuntimeError('Port 19014 already in use, check WebSim')
        with (w/'logs/websim.log').open('a') as out:
            p=subprocess.Popen([sys.executable,'-u','app.py'],cwd=w.parent/'WebSim',env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        (w/'websim.pid').write_text(str(p.pid))
        for _ in range(150):
            time.sleep(2)
            if p.poll()!=None:break
            if health():return
        raise RuntimeError("check logs/websim.log")
if __name__=='__main__':ensure();print('CPU WebSim ready')
