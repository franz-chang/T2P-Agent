import os, sys, json, gzip, hashlib, time, random, math, statistics, collections
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parent
sys.path.insert(0,str(W/'runtime'))
F=W/'runtime/artifacts/stage1_glm'
OP=W/'src/opd'
A=D/'private'
R=D/'results'
G=(W/'six-gpus.txt').read_text().splitlines()
M=W.parent/'Qwen3.5-4B'
FAIR=Path(os.environ['T2P_FAIR_ROOT'])
T=Path(os.environ['T2P_PANEL_ROOT'])
seeds=[13,29,47,61,79]
os.umask(0o077)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def lines(f):return list(map(json.loads,f.open()))
def put(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(f)
def stamp():return time.strftime('%F %T')
def seq(s):return read(F/'data'/(s+'_sequences.json'))
def panel():
    assert sha(A/'pages.gz')==os.environ['T2P_PAGES_SHA256']
    return json.load(gzip.open(A/'pages.gz'))
def table3():
    assert sha(T/'manifest.json')==os.environ['T2P_PANEL_SHA256']
    m=read(T/'manifest.json')
    for n in ('public/catalog.json','public/inputs.jsonl'):
        assert sha(T/n)==m['files'][n]
    rows=lines(T/'public/inputs.jsonl')
    assert len(rows)==len(set(r['key'] for r in rows))==10000 and m['seeds']==seeds
    return rows
def rows_for(kind):
    if kind=='four':return table3()
    sp='val' if kind=='val' else 'test'
    return [r for r in panel()['rows'] if r[0]==sp]
def out(job,j):return A/job/f'{j:05d}.json'
def label(sp):
    rows=rows_for(sp)
    ts=read(F/'data'/(sp+'_timestamps.json'))
    udata=seq(sp)
    cap=set()
    for u,h in udata.items():
        c=collections.Counter(ts[u])
        ix=[t for t in range(5,len(h)) if c[ts[u][t]]==1]
        cap.update((u,t) for t in random.Random('cap5:42:'+u).sample(ix,min(5,len(ix))))
    assert {(r[1],r[2]) for r in rows}==cap and len(cap)==len(rows)
    assert all(udata[u][max(0,t-50):t]==h and len(set(ids['bert4rec']))==24 for _,u,t,h,ids in rows)
    return [udata[u][t] for _,u,t,h,ids in rows]
def preflight():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    pp=panel()
    assert len(G)==len(set(G))==6
    small={x['user'] for x in read(OP/'comparison_prefixes.json')['test']}
    result=dict(version=pp['version'],rankers=pp['rankers'],panel=sha(A/'pages.gz'),four_card_pages=len(table3()),seeds=seeds)
    for sp in ['val','test']:
        ys=label(sp);rows=rows_for(sp)
        visible=[u for y,(_,u,t,h,ids) in zip(ys,rows) if y in ids['bert4rec']]
        result[sp]=dict(prefixes=len(rows),users=len(set(r[1] for r in rows)),visible=len(visible),visible_users=len(set(visible)))
        if sp=='test':
            rest=[r for r in rows if r[1] not in small]
            assert len(rest)==read(A/'expected.json')['heldout_prefixes'] and len(set(r[1] for r in rest))==read(A/'expected.json')['heldout_users']
            assert len(visible)==read(A/'expected.json')['test_visible'] and len(set(visible))==read(A/'expected.json')['test_visible_users']
            result['excluding_pilot']=len(rest)
    assert result['val']['visible']==read(A/'expected.json')['val_visible']
    put(R/'panel.json',result)
    print(result)
if __name__=='__main__':preflight()
