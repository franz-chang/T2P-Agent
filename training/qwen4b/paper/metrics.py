from common import *
from statistics import mean
from collections import defaultdict,Counter
import numpy as np

def scores(q,i):
    assert abs(sum(q)-1)<1e-5 and min(q)>=0
    a=sum(x>q[i] for x in q)
    b=q.count(q[i])
    return [-math.log(max(1.e-30,q[i])),mean(1/(j+1) for j in range(a,a+b)),(1/b if not a else 0.)]

def aggregate(rows):
    users=defaultdict(list)
    for u,v in rows:users[u].append(v)
    return {u:np.mean(v,axis=0).tolist() for u,v in users.items()}

def fixed(rows):
    vals=aggregate(rows)
    return dict(users=len(vals),pages=len(rows),**(dict(zip(['NLL','MRR','Hit1'],np.mean(list(vals.values()),axis=0).tolist())) if vals else {}))

def action(page,seed,j,k):
    return random.Random(f'websim42:{seed}:{j}:{k}').choices(range(len(page['act'])),weights=page['act'])[0]

def extract(rows,ys,ranker,outputs):
    data=[]
    fallback=pages=0
    for j,(_,u,t,h,ids) in enumerate(rows):
        target=ys[j]
        order=ids[ranker]
        pos=order.index(target) if target in order else None
        first=pos//8 if pos is not None else None
        pred=outputs(j)
        assert len(pred)==3
        for k,p in enumerate(pred):
            assert p['ids']==order[8*k:8*k+8] and len(p['act'])==8+int(k<2)
            assert len(p['prob'])==8 and min(p['act'])>=0 and abs(sum(p['act'])-1)<1e-5
            pages+=1;fallback+=int(any(c.get('fallback',False) for c in p.get('states',[])))
        fx=scores(pred[first]['prob'],pos%8) if first is not None else None
        trials=[]
        for seed in seeds:
            acts=[]
            for k,p in enumerate(pred):
                slot=action(p,seed,j,k)
                assert slot<8 or (slot==8 and k<2)
                acts.append(slot)
                if slot<8:break
            assert slot<8
            hit=(order[k*8+slot]==target)
            assert not hit or k==first
            trials.append(dict(seed=seed,actions=acts,hit=int(hit),last=k))
        data.append(dict(j=j,user=u,t=t,first=first,fx=fx,trials=trials,hit=mean(a['hit'] for a in trials)))
    return data,dict(fallback_pages=fallback,scored_pages=pages)

def summary(data):
    reach=[r for r in data if r['first'] is not None]
    later=[r for r in reach if r['first']>0]
    allrate=mean(r['hit'] for r in data)
    rate=mean(r['hit'] for r in reach)
    cov=len(reach)/len(data)
    assert abs(rate*cov-allrate)<1e-10
    attempts=sum(len(a['actions']) for r in data for a in r['trials'])
    stats=dict(prefixes=len(data),users=len({r['user'] for r in data}),reachable=len(reach),Coverage=cov,
               All=allrate,Reach=rate,Nav=mean(int(a['last']>=r['first']) for r in later for a in r['trials']) if later else None,
               nav_prefixes=len(later),Valid=1.0,valid_actions=attempts,attempts=attempts)
    failure={}
    for k in range(3):
        group=[r for r in reach if r['first']==k]
        counts=Counter('early_click' if a['last']<k else 'hit' if a['hit'] else 'arrived_miss'
                       for r in group for a in r['trials'])
        assert sum(counts.values())==len(group)*5
        failure[str(k+1)]=dict(prefixes=len(group),early_click=counts['early_click'],other_not_reached=0,
                               arrived_miss=counts['arrived_miss'],hit=counts['hit'])
    lengths={str(lo)+'-'+str(hi):fixed([(r['user'],r['fx']) for r in reach if lo<=r['t']<=hi])
             for lo,hi in [(5,10),(11,20),(21,50),(51,100000)]}
    return dict(fixed=fixed([(r['user'],r['fx']) for r in reach]),browse=stats,failures=failure,history=lengths)

def paired(a,b):
    assert len(a)==len(b)
    stats=defaultdict(lambda:np.zeros(3))
    for x,y in zip(a,b):
        assert all(x[k]==y[k] for k in ('j','user','first','t'))
        if x['fx'] is not None:
            stats[x['user']]+=np.array([x['fx'][0]-y['fx'][0],y['hit']-x['hit'],1])
        else:stats[x['user']]+=0
    m=np.stack(list(stats.values()))
    n=len(m)
    def calc(v):
        w=v[:,2]>0
        return np.mean(v[w,0]/v[w,2]),v[:,1].sum()/v[:,2].sum()
    rng=np.random.default_rng(42)
    ci=np.quantile([calc(m[rng.integers(n,size=n)]) for _ in range(2000)],[.025,.975],axis=0)
    return dict(users=n,draws=2000,delta_nll=calc(m)[0],delta_reach=calc(m)[1],ci_nll=ci[:,0].tolist(),ci_reach=ci[:,1].tolist())

def baselines():
    from t2p.prior import PriorPredictor,torch
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not torch.cuda.is_available()
    prior=PriorPredictor(F/'prior/m1_gru.pt')
    ys=label('test')
    rows=rows_for('test')
    def predict(j):
        h=rows[j][3]
        ii=[prior.vocab[i] for i in h if i in prior.vocab][-prior.max_len:] or [0]
        with torch.no_grad():logits=prior.model(torch.tensor([ii]))[0]
        for k in range(3):
            ids=rows[j][4]['bert4rec'][8*k:8*k+8]
            ix=[prior.vocab.get(i,0) for i in ids]
            probs=[1/8]*8 if 0 in ix else logits[ix].double().softmax(-1).tolist()
            yield dict(ids=ids,prob=probs,act=[1/(8+(k<2))]*(8+(k<2)))
    d,_=extract(rows,ys,'bert4rec',lambda j:list(predict(j)))
    ans=summary(d)
    uniform=scores([1/8]*8,0)
    first=mean(int(y==r[4]['bert4rec'][0]) for y,r in zip(ys,rows))
    assert ans['fixed']['pages']==read(A/'expected.json')['test_visible'] and ans['fixed']['users']==read(A/'expected.json')['test_visible_users']
    save=dict(GRU=ans['fixed'],Uniform=dict(zip(['NLL','MRR','Hit1'],uniform)),RandomLegal=ans['browse'],first_card_all=first)
    print(save,flush=True)
    put(R/'baselines.json',save)

def load(job,j):
    d=read(out(job,j))
    assert d['index']==j and d['sha']==plan[job]['sha'] and d['job']==job
    return d['pages']

def score4():
    assert sha(FAIR/'score.py')==os.environ['T2P_SCORER_SHA256']
    sys.path.insert(0,str(FAIR))
    import score as orig
    assert sha(T/'private/reference.jsonl')==read(T/'manifest.json')['files']['private/reference.jsonl']
    refs={q['key']:q for q in lines(T/'private/reference.jsonl')}
    by=defaultdict(list)
    for j,row in enumerate(table3()):
        v=load('r2_four',j)[0]; ref=refs[row['key']]
        assert v['ids']==row['cards'] and len(v['act'])==5
        x=dict(model=row['backbone'],idx=row['user_index'],step=row['step'],probs=v['act'],cards=v['ids'],
               reference=ref['ref'],target=ref['target'],seconds=v['seconds'])
        x['choices']=[orig.independent(x,s) for s in seeds]
        by[x['model']].append(x)
    assert sorted(map(len,by.values()))==[5000,5000]
    cells={k:[orig.metric(v,j) for j in range(5)] for k,v in by.items()}
    put(A/'four_actions.json',by)
    return dict(per_seed=cells,macro=orig.stats(sum(cells.values(),[])),seeds=seeds)

def diagnostics():
    rows=rows_for('val');ys=label('val')
    parts=defaultdict(list)
    for j,(_,u,t,h,ids) in enumerate(rows):
        y=ys[j];order=ids['bert4rec']
        if y not in order:continue
        k,i=divmod(order.index(y),8)
        before=load('r3_val',j)[k];after=load('r4_val',j)[k]
        assert before['ids']==after['ids']==order[k*8:k*8+8]
        changed=max(abs(a-b) for a,b in zip(before['prob'],before['q']))>1e-7
        for group in (['all','changed'] if changed else ['all']):
            for key,q in [('before',before['prob']),('target',before['q']),('after',after['prob'])]:
                parts[group+'_'+key].append((u,scores(q,i)))
    return {k:fixed(v) for k,v in parts.items()}

def report(job):
    global plan
    plan=read(R/'plan.json')['jobs']
    if job=='r2_four':result=score4()
    elif job=='intervene':
        from interventions import summary_perturb
        result=summary_perturb(load,label('test'),rows_for('test'),fixed,scores)
    elif job=='r4_val':result=diagnostics()
    elif job=='r3_val':
        for j in range(plan[job]['count']):
            assert len(load(job,j))==3
        result=dict(pending='r4_val')
    else:
        kind=plan[job]['kind']
        data,meta=extract(rows_for(kind),label('test'),kind,lambda j:load(job,j))
        pilot={x['user'] for x in read(OP/'comparison_prefixes.json')['test']}
        put(A/(job+'_traces.json'),data)
        result=dict(full=summary(data),without_pilot=summary([r for r in data if r['user'] not in pilot]),**meta)
        if job=='t2p':
            result['paired_vs_sft']=paired(read(A/'sft_traces.json'),data)
        if kind!='bert4rec':
            allrows=[r[4] for r in rows_for(kind)]
            common={j for j,(ys,maps) in enumerate(zip(label('test'),allrows)) if all(ys in v for v in maps.values())}
            result['common']=summary([r for r in data if r['j'] in common])
            main=read(A/(job.split('_')[0]+'_traces.json'))
            result['bert_common']=summary([r for r in main if r['j'] in common])
    put(R/(job+'.json'),result)
if __name__=='__main__':
    if sys.argv[1]=='cpu':baselines()
    else:report(sys.argv[1])
