"""Frozen model inference. No validation/test label reads."""
from common import *
import torch
from scripts import run as r
from t2p.prior import PriorPredictor
from t2p.protocol import joint_target
from t2p.policy import context_for
from copy import deepcopy

def initialize():
    global cards,items,prior,four
    cards=panel()['cards']
    items=read(F/'data/items.json')
    prior=PriorPredictor(F/'prior/m1_gru.pt')
    four={k:dict(**v,metadata_source='MovieLens 1M movies.dat',metadata_as_of='unknown_static_catalog') for k,v in read(T/'public/catalog.json').items()}
    assert sha(F/'prior/m1_gru.pt')==read(W/'source.json')['input_provenance']['prior_sha256']

def pages(row,kind):
    if kind=='four':
        feed=r.Feed(row['history'],prior,four,page_size=4,max_steps=1)
        x=feed.page_objective([feed.card(i) for i in row['cards']],0,False,
           renderer='websim_api_grid_v1',websim={'model':row['backbone'],'dataset':'ml1m'})
        pg=x['page_context']
        pg['legal_actions'].append({'type':'SKIP'})
        pg.pop('page_version')
        pg['page_version']=hashlib.sha256(json.dumps(pg,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
        yield x
        return
    _,u,t,h,ids=row
    model='bert4rec' if kind=='val' else kind
    settings=dict(url='http://127.0.0.1:19014',dataset='ml1m',model=model)
    feed=r.WebSimFeed(h,prior,items,settings)
    for k in range(3):
        cs=[feed.web_card(cards[i]) for i in ids[model][8*k:8*k+8]]
        yield feed.page_objective(cs,k,k<2,renderer='websim_api_grid_v1',websim=settings)

def mix(cs,field):
    p=[math.fsum(c['weight']*v for c,v in zip(cs,vs)) for vs in zip(*(c[field] for c in cs))]
    assert min(p)>=0 and math.isclose(sum(p),1,abs_tol=1e-5)
    return p

def rules4():
    return {r.Tendency(x['direction'],x['window'],x['min_count']):x
            for x in read(OP/'round_004/calibration.json') if x['alpha']>0}

def calibrate(x,cs,rs):
    options=[s for s in rs if s.supported(x,cs)]
    if not options:return mix(cs,'click_probabilities'),None
    s=min(options,key=lambda v:(-rs[v]['check_delta'],v))
    return joint_target(cs,s,x,rs[s]['alpha'])[2],rs[s]

def infer(policy,mem,x,kind,u,seed,rules=None):
    torch.manual_seed(seed)
    start=time.monotonic()
    if kind=='four':
        z=policy.state(x)
        cs=[dict(state=z,weight=1.,fallback=z==r.UNKNOWN_STATE)]
    else:
        cs=policy.sample_states(x,3)
    for c in cs:
        ctx=context_for(x,c['state'],mem,5,exclude_user=u)
        act,click=policy.distributions(ctx)
        c.update(actions=act,click_probabilities=click,
                 windows=[[w['trajectory_id'],w['position'],w['memory_role'],w['case_id']] for w in ctx['retrieved']])
    result=dict(version=x['page_context']['page_version'],ids=r.click_items(x),states=cs,
                prob=mix(cs,'click_probabilities'),act=mix(cs,'actions'),seconds=time.monotonic()-start,seed=seed)
    assert len(result['act'])==len(x['page_context']['legal_actions'])
    if rules is not None: result['q'],result['rule']=calibrate(x,cs,rules)
    return result

def main(job,rank):
    assert 0<=rank<6 and os.environ['CUDA_VISIBLE_DEVICES']==G[rank] and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    spec=read(R/'plan.json')['jobs'][job]
    kind=spec['kind']
    rows=rows_for(kind)
    assert len(rows)==spec['count']
    initialize()
    ad=Path(spec['adapter']) if spec['adapter'] else None
    if ad:
        assert sha(ad/'adapter_model.safetensors')==spec['sha']
        assert read(ad/'t2p_v2.json')['memory_mode']=='dual-v1'
    assert sha(W/'replay/replay.jsonl')==read(W/'source.json')['input_provenance']['replay_sha256']
    mem=r.ReplayMemory(list(r.read_rows(W/'replay/replay.jsonl')),seq('replay'),mode='dual-v1')
    torch.manual_seed(42)
    policy=r.QwenPolicy(M,ad,max_tokens=6144)
    assert not policy.model.training and policy.code_mode=='fixed'
    rules=rules4() if job=='r3_val' else None
    if kind=='intervene':
        from interventions import donors,perturb
        pairs=donors(rows)
    for j in range(rank,len(rows),6):
        f=out(job,j)
        if f.is_file():
            assert read(f)['sha']==spec['sha'] and read(f)['index']==j
            continue
        row=rows[j]
        ans=[]
        for k,x in enumerate(pages(row,'bert4rec' if kind=='intervene' else kind)):
            if kind=='intervene':
                donor=pairs.get((j,k))
                alt=read(out('t2p',donor))['pages'][k] if donor is not None else None
                original=read(out('t2p',j))['pages'][k]
                ans.append(perturb(policy,mem,x,row[1],original,alt))
                continue
            seed=4200000+3*j+k+(1000000 if job=='r4_val' else 0)
            ans.append(infer(policy,mem,x,kind,None if kind=='four' else row[1],seed,rules))
        put(f,dict(index=j,sha=spec['sha'],job=job,pages=ans))
        if j//6%10==0:print(stamp(),job,rank,j,len(rows),flush=True)
    print(stamp(),job,'done',rank,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
