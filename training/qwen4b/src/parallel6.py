"""Independent local workers for the Qwen3.5-4B dual experiment. Run inside the pinned runtime."""
import contextlib, os, sys, time, json, random, pathlib, subprocess, hashlib, shutil, fcntl, traceback
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from pathlib import Path
P=Path(__file__).resolve().parent
W=P.parent
D=W/'runtime'
sys.path.insert(0,str(D))
from scripts import run as r
os.chdir(D)
O=P/'opd'
S=W/'sft'/'adapter'
F=D/'artifacts/stage1_glm'
M=W.parent/'Qwen3.5-4B'
budget=r.read_json(W/"budget.json")["max_tokens"] if (W/"budget.json").exists() else 8192
A=SimpleNamespace(model=M,max_tokens=budget,seed=42,rag_k=5,validation_states=3,grad_accum=8,
    epochs=1,learning_rate=1e-5,compare=True,replay_weight=0.1,state_candidates=3,rounds=4,compare_pages=100)
fixed=r.Tendency('CONTINUE',3,2)
refs=r.read_json(O/'comparison_prefixes.json')
assert {k:len(v) for k,v in refs.items()}==dict(rollout=100,fit=1000,check=1000,validation=32,test=50)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def put(p, obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    t.replace(p)
def say(**fields):
    print(json.dumps(dict(ts=time.strftime('%F %T'),**fields)),flush=True)
def folder(n):return O/f'round_{n:03d}'
def seed(n,k,i): return 42+100000*n+10000*['rollout','fit','check'].index(k)+i
def jobs(n):return [(k,i) for i in range(1000) for k in ('fit','check')]
def ref(k,i):
    a=refs[k][i]
    return a['user'],a['prefix_length']
def cache(n,k,i):return folder(n)/'cache'/k/f'{i:04d}.json'
def adapter(n):return S if n==1 else Path(r.read_json(folder(n-1)/'manifest.json')['output_adapter'])
def load_data(full=False):
    from t2p.prior import PriorPredictor,sequence_fingerprint
    splits={s:r.read_json(F/'data'/f'{s}_sequences.json') for s in r.SPLITS}
    r.validate_splits(splits)
    for k,split in [('fit','fit'),('check','check'),('validation','val'),('test','test'),('rollout','replay')]:
        assert r.validate_refs(refs[k],splits[split])==r.prefix_refs(splits[split],len(refs[k]),42+(k=='rollout'))
    if not full:return splits
    import torch
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'] in (W/'six-gpus.txt').read_text().splitlines()
    priorfile=F/'prior/m1_gru.pt'
    prior=PriorPredictor(priorfile)
    provenance=r.read_json(S/'t2p_v2.json')['provenance']
    assert digest(priorfile)==provenance['prior_sha256']
    assert sequence_fingerprint(splits['replay'])==prior.training_sequences_sha256==provenance['replay_users_and_sequences_sha256']
    assert digest(W/'replay/replay.jsonl')==provenance['replay_sha256']
    assert digest(W/'replay/reflections.jsonl')==r.read_json(W/'sft/manifest.json')['reflection_sha256']
    settings=provenance['websim']
    assert settings==dict(url='http://127.0.0.1:19014',dataset='ml1m',model='bert4rec')
    assert 'bert4rec' in r.WebSimSession(**settings).request('/health')['datasets']['ml1m']['available_models']
    items=r.read_json(F/'data/items.json')
    assert not any('metadata_available_at' in x for x in items.values())
    def feed(history):return r.WebSimFeed(history,prior,items,settings)
    rows=list(r.read_rows(W/'replay/replay.jsonl'))
    memory=r.ReplayMemory(rows,splits['replay'],mode='dual-v1')
    return splits,feed,rows,memory
def frozen_policy(n):
    snap=adapter(n)
    assert r.read_json(snap/'t2p_v2.json')==r.read_json(S/'t2p_v2.json')
    return r.QwenPolicy(M,snap,max_tokens=budget)
def read_rollouts(n,partial=False):
    f=folder(n)
    tr=list(r.read_rows(f/'trajectories.jsonl'))
    ps=list(r.read_rows(f/'tendencies.jsonl'))
    assert len(tr)==100 or (partial and 0<len(tr)<=100)
    assert len(ps)==len(set(p['trajectory_index'] for p in ps))
    rules={r.parse_tendency(p['tendency'],tr[p['trajectory_index']]) for p in ps}
    return tr,ps,rules
def run_shard(n,rank,kind,preflight=False):
    splits,feed,rows,mem=load_data(True)
    policy=frozen_policy(n)
    say(stage='model_loaded',gpu=rank,kind=kind,round=n,device=os.environ['CUDA_VISIBLE_DEVICES'])
    if kind=='calibration':
        rules=read_rollouts(n,partial=preflight)[2]
        if n==1:rules.add(fixed)
        pending=[(k,i) for i in range(rank,1000,6) for k in ('fit','check')]
    else:
        assert n in range(1,5) and kind=='rollout'
        pending=[('rollout',i) for i in range(rank,100,6)]
    if preflight:pending=pending[:1]
    for j,(k,i) in enumerate(pending,1):
        p=cache(n,k,i)
        u,t=ref(k,i)
        key=[n,k,i,u,t,seed(n,k,i)]
        if p.exists():
            assert r.read_json(p)['key']==key
            continue
        for attempt in range(4):
            try:
                policy.torch.manual_seed(key[-1])
                if k=='rollout':
                    traj=r.trace(r.prefix_feed(feed,splits['replay'],u,t),mem,5,random.Random(key[-1]),
                                 policy,state_samples=3,exclude_user=u)
                    try:
                        prop=policy.analyze(traj)
                        r.parse_tendency(prop,traj)
                    except ValueError:prop=None
                    result=dict(trajectory=traj,proposal=prop)
                else:
                    diag={}
                    with contextlib.redirect_stdout(sys.stderr):
                        data=r.calibration_rows(splits[k],[(u,t)],feed,policy,mem,5,rules,3,None,diag)
                    result=dict(rows=data,diagnostics=diag)
                break
            except r.WebSimError:
                if attempt==3:raise
                time.sleep(3*(attempt+1))
        put(p,dict(key=key,**result))
        say(stage=kind,gpu=rank,round=n,split=k,index=i,processed=j,total=len(pending))
    say(stage='worker_complete',gpu=rank,kind=kind,round=n)

def join(n,k,i):
    x=r.read_json(cache(n,k,i))
    assert x['key']==[n,k,i,*ref(k,i),seed(n,k,i)]
    return x
def merge_rollouts(n):
    f=folder(n)
    records=[join(n,'rollout',i) for i in range(100)]
    r.write_rows(f/'trajectories.jsonl',[x['trajectory'] for x in records])
    r.write_rows(f/'tendencies.jsonl',[dict(trajectory_index=i,tendency=x['proposal']) for i,x in enumerate(records) if x['proposal'] is not None])
def merged(n,k):
    data=[]
    totals=r.Counter()
    for i in range(1000):
        x=join(n,k,i)
        for field in ('prefixes','visible_prefixes','pages','visible_pages','visible_rows_with_candidate_distributions'):
            totals[field]+=x['diagnostics'][field]
        assert len(x['rows'])<=1
        if x['rows']:assert x['rows'][0][0]==ref(k,i)[0]
        data.extend(x['rows'])
    assert totals['prefixes']==1000 and len(data)==totals['visible_rows_with_candidate_distributions']
    totals.update(next_item_visible_prefix_rate=r.rate(totals['visible_prefixes'],totals['prefixes']),
                  next_item_visible_page_rate=r.rate(totals['visible_pages'],totals['pages']))
    return data,dict(totals)
def targets_for(n,panel):
    f=folder(n)
    tr,ps,rules=read_rollouts(n)
    fit,fd=merged(n,'fit')
    check,cd=merged(n,'check')
    all_reports=r.calibrate(rules|{fixed} if n==1 else rules,fit,check,r.CalibrationConfig())
    reports={x:all_reports[x] for x in rules}
    targets=list(r.make_targets(tr,reports))
    put(f/'calibration.json',list(all_reports.values()))
    put(f/'calibration_diagnostics.json',dict(fit=fd,check=cd))
    r.write_rows(f/'distillation_targets.jsonl',targets)
    fixed_targets=[]
    if n==1:
        fixed_targets=list(r.make_targets(tr,{fixed:all_reports[fixed]}))
        r.write_rows(f/'fixed_distillation_targets.jsonl',fixed_targets)
        panel=r.comparison_panel(targets,fixed_targets,100)
    selected=r.match_panel(targets,panel) if n==1 else targets
    shared=r.match_panel(fixed_targets,panel)
    r.write_rows(f/'selected.jsonl',selected)
    r.write_rows(f/'shared.jsonl',shared)
    overview=dict(round=n,snapshot=str(adapter(n)),trajectories=len(tr),proposals=len(ps),fit_rows=len(fit),
                  check_rows=len(check),accepted_rules=sum(v['alpha']>0 for v in reports.values()),targets=len(targets))
    say(stage='calibrated',selected=len(selected),**overview)
    return tr,reports,overview,panel,selected,shared
def train_arm(n,name):
    splits,feed,rows,mem=load_data(True)
    f=folder(n)
    reflections=list(r.read_rows(W/'replay/reflections.jsonl'))
    assert all(x.get('split')=='replay' and x['user'] in splits['replay'] for x in reflections)
    from prepare import CachedMemory
    supervised=list(r.examples(rows,reflections,CachedMemory(W),5))
    assert {'state','action','reflection'} <= {x['mode'] for x in supervised}
    val=r.validate_refs(refs['validation'],splits['val'])
    def validation(policy):
        policy.torch.manual_seed(42)
        return r.validate_policy(policy,splits['val'],val,feed,mem,5,3)
    def save(policy,path):
        policy.save(path)
        put(path/'t2p_v2.json',r.read_json(S/'t2p_v2.json'))
    dest=f/({'main':'adapter','joint':'joint_adapter','fixed_rule':'fixed_adapter','single_round':'single_round_adapter'}[name])
    if (dest/'fit_result.json').is_file() and (dest/'adapter_model.safetensors').stat().st_size>0:
        put(f/(name+'.json'),r.read_json(dest/'fit_result.json'))
        return
    tmp=f/('.'+dest.name+'-work-'+str(os.getpid()))
    selected=list(r.read_rows(f/('shared.jsonl' if name=='fixed_rule' else 'selected.jsonl')))
    assert selected
    grid=[(0.1,0.1),(1.0,0.1)] if name=='joint' else [(0.0,0.1)]
    try:
        stats=r.fit_opd_adapter(A,adapter(n),selected,supervised,grid,validation,save,tmp,42+n,epochs=2 if name=='single_round' else 1)
    except r.ValidationCoverageError as e:
        if name!='joint':raise
        put(f/(name+'.json'),dict(skipped=str(e),candidate_metrics=str(tmp.with_name(tmp.name+'_validation_candidates.json'))))
        return
    assert stats['updates']>0 and (tmp/'adapter_model.safetensors').stat().st_size>0
    stats['adapter']=str(dest)
    stats['weights_changed']=digest(tmp/'adapter_model.safetensors')!=digest(adapter(n)/'adapter_model.safetensors')
    assert stats['weights_changed'], 'updated adapter unchanged'
    put(tmp/'fit_result.json',stats)
    tmp.rename(dest)
    put(f/(name+'.json'),stats)
    say(stage='trained',name=name,round=n,updates=stats['updates'],loss=stats['mean_loss'])

if __name__=='__main__':
    n,kind,rank=int(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    assert __debug__ and n in range(1,5) and rank in range(6)
    if kind=='train':train_arm(n,'main')
    elif kind=='validate':
        splits,feed,_,mem=load_data(True)
        val=r.validate_refs(refs['validation'],splits['val'])
        policy=frozen_policy(1)
        policy.torch.manual_seed(42)
        put(O/'sft_val.json',r.validate_policy(policy,splits['val'],val,feed,mem,5,3))
    else:run_shard(n,rank,kind)
