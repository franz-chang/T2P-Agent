"""Export frozen WebSim cap5 panels without next-event labels."""
from pathlib import Path
import gzip, json, os, subprocess, hashlib, sys
import numpy as np
import app, experiment as ex
assert os.environ['CUDA_VISIBLE_DEVICES']==''
os.umask(0o077)
P=Path('private')
dest=Path(__file__).resolve().parent/'private'
rec=app.get_recommender('ml1m')
web=Path(os.environ['T2P_WEBSIM_ROOT'])
sha=subprocess.check_output(['git','-C',str(web),'rev-parse','HEAD'],text=True).strip()
assert sha=='0704f12e2e1920517d31417c4a3af45adc48fcc1'
assert not subprocess.check_output(['git','-C',str(web),'status','--porcelain','--untracked-files=no'])
prefix=list(map(json.loads,gzip.open(P/'prefix.gz')))
models=['bert4rec','sasrec','gru4rec']
matrices={}
for m in models:
    assert json.loads(Path('results',m+'.json').read_text())['sha']==rec.model_digests[m]
    matrices[m]=np.load(P/(m+'.npy'))
    assert matrices[m].shape==(len(prefix),24)
cards={}
rows=[]
for j,(split,u,t,selected,h) in enumerate(prefix):
    if not selected: continue
    lists={}
    for m in models if split=='test' else models[:1]:
        ids=list(map(str,matrices[m][j]))
        assert len(set(ids))==24 and '0' not in ids and not set(h[-20:])&set(ids)
        lists[m]=ids
        for i in ids:
            if i not in cards:
                c=ex.canonical(rec.movie_card(i),rec.dataset_dir)
                assert str(c['id'])==i
                cards[i]={k:c.get(k) for k in ('id','title','image','rating_value','heat_celsius')}
    rows.append([split,u,t,h,lists])
assert len(rows)==5473
with gzip.open(dest/'pages.gz','wt') as out:
    json.dump(dict(version=sha,rankers={m:rec.model_digests[m] for m in models},cards=cards,rows=rows),out)
print(sha,len(rows),len(cards),hashlib.sha256((dest/'pages.gz').read_bytes()).hexdigest())
