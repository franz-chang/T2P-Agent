"""Only start evaluation after the four-round controller has committed its final choice."""
from common import *
import fcntl, subprocess, traceback
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
status=D/'status.json'
lock=(D/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def report(stage,**kw):
    d=dict(stage=stage,time=stamp(),pid=os.getpid(),**kw)
    put(status,d);print(json.dumps(d),flush=True)
def verify():
    assert (W/'logs/papercheck.log').read_text().strip().endswith('CPU_PIPELINE_CHECK_OK')
    assert read(R/'panel.json')['panel']==sha(A/'pages.gz')
    assert read(R/'baselines.json')['RandomLegal']['prefixes']==2849
    assert read(W/'budget.json')['max_tokens']==6144
    assert len(set(G))==6
    assert read(W/'sft/schedule.json')['memory_mode']=='dual-v1'
    assert read(W/'sft/schedule.json')['seed']==42
    assert read(W/'sft/schedule.json')['model']==str(M)
    subprocess.run(['sha256sum','--quiet','-c','paper/pin.sha256'],cwd=W,check=True)

def available():
    lines=subprocess.check_output(['nvidia-smi','-i','0,1,2,3,4,5','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    m=[s.replace(' ','').split(',') for s in lines]
    assert [a[1] for a in m]==G and [int(a[0]) for a in m]==list(range(6))
    return [int(a[2]) for a in m]

def wait_training():
    last=None
    while True:
        state=read(W/'status.json')['stage']
        if state in ('complete','complete_with_skips') and (OP/'manifest.json').exists():
            training=(W/'controller.lock').open('a')
            try:fcntl.flock(training,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                training.close();time.sleep(15);continue
            return training
        if state!=last:
            report('waiting_training',training=state)
            last=state
        time.sleep(60)

def changed(record):
    w=record['target_conditional_clicks']
    return any(abs(x-y)>1e-7 for c,row in zip(record['state_candidates'],w)
               for x,y in zip(c['click_probabilities'],row))

def freeze():
    verify()
    s=W/'sft/adapter'
    m=read(OP/'manifest.json')
    assert read(W/'sft/manifest.json')['updates']==2284 and len(m['rounds'])==4
    assert sha(s/'adapter_model.safetensors')==sha(W/'sft/checkpoints/step_002284/adapter/adapter_model.safetensors')
    models=[s]
    vals=[read(OP/'sft_val.json')]
    info=[]
    for n,q in enumerate(m['rounds'],1):
        f=OP/f'round_{n:03d}'
        assert read(f/'manifest.json')==q and q['round']==n
        ad=Path(q['output_adapter'])
        assert ad==(f/'adapter' if q['fit']['updates'] else models[-1])
        assert sha(ad/'adapter_model.safetensors')==q['adapter_sha256']
        models.append(ad);vals.append(q['fit']['validation'])
        ts=lines(f/'trajectories.jsonl');selected=lines(f/'selected.jsonl')
        assert len(ts)==100 and len(selected)==q['selected']
        visited=sum(map(len,ts))
        actual=len({(z['trajectory_index'],z['step']) for z in selected if changed(z)}) if q['fit']['updates'] else 0
        reports=read(f/'calibration.json')
        if n==1:
            from t2p.protocol import parse_tendency
            unique={parse_tendency(z['tendency'],ts[z['trajectory_index']]) for z in lines(f/'tendencies.jsonl')}
            distinct=len(unique)
        else:distinct=len(reports)
        info.append(dict(round=n,trajectories=len(ts),visited=visited,proposals=q['proposals'],
            distinct=distinct,accepted=q['accepted_rules'],selected=len(selected),update_pages=actual,
            update_coverage=actual/visited if visited else None,optimizer_steps=q['fit']['updates'],
            val_nll=vals[-1]['next_item_nll'],sha=q['adapter_sha256']))
    valid=[(v['next_item_nll'],j) for j,v in enumerate(vals) if v['legal_action_rate']==1 and v['visible_targets']
           and v['next_item_nll'] is not None and math.isfinite(v['next_item_nll'])]
    loss,idx=min(valid)
    assert str(models[idx])==m['final_adapter'] and loss==m['validation_nll']
    assert sum(z['optimizer_steps'] for z in info)==m['total_updates']
    jobs={}
    def add(name,kind,ad):
        jobs[name]=dict(kind=kind,adapter=str(ad) if ad else None,
            sha=sha(ad/'adapter_model.safetensors') if ad else 'base-'+sha(M/'config.json'),
            count=dict(val=2624,four=10000).get(kind,2849))
    add('sft','bert4rec',s);add('t2p','bert4rec',models[idx])
    add('r3_val','val',models[3]);add('r4_val','val',models[4])
    add('r2_four','four',models[2]);add('base','bert4rec',None)
    add('intervene','intervene',models[idx])
    for model in ('sasrec','gru4rec'):
        for name,ad in [('sft',s),('t2p',models[idx])]:add(name+'_'+model,model,ad)
    plan=dict(seed=42,training_repeats=1,model=str(M),memory='dual-v1',chosen=idx,val_nll=loss,
              training_manifest=sha(OP/'manifest.json'),pin=sha(D/'pin.sha256'),rounds=info,jobs=jobs)
    if (R/'plan.json').exists():assert read(R/'plan.json')==plan
    else:put(R/'plan.json',plan)
    return jobs

def run(job,spec,training):
    n=spec['count']
    def count():return sum(1 for _ in (A/job).glob('*.json'))
    for attempt in range(3):
        if count()==n:break
        assert count()<n
        mem=available()
        while max(mem)>1536:
            report('waiting_for_free_gpus',job=job,memory=mem,done=count(),total=n)
            time.sleep(90);mem=available()
        procs=[]
        for rank,device in enumerate(G):
            with (W/'logs'/f'paper_{job}_{rank}.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',str(D/'predict.py'),job,str(rank)],
                    cwd=W/'runtime',env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),training.fileno()))
                procs.append(proc)
        while True:
            active=[p.pid for p in procs if p.poll() is None]
            report('evaluating',job=job,done=count(),total=n,attempt=attempt+1,workers=active,
                   failed=[p.pid for p in procs if p.returncode not in (None,0)])
            if not active:break
            time.sleep(45)
        if all(p.returncode==0 for p in procs) and count()==n: break
        if attempt==2:raise RuntimeError((job,[p.returncode for p in procs],count()))
        time.sleep(30)
    assert count()==n
    report('scoring',job=job,done=n,total=n)
    subprocess.run([sys.executable,'-u',str(D/'metrics.py'),job],check=True,cwd=W,pass_fds=(lock.fileno(),training.fileno()))
    assert read(R/(job+'.json'))

def main():
    verify()
    if sys.argv[1:]==['--check']:
        print('Queue guards passed',available());return
    assert not sys.argv[1:]
    training=wait_training()
    jobs=freeze()
    for job,spec in jobs.items():
        if not (R/(job+'.json')).exists():run(job,spec,training)
    put(R/'complete.json',{f:sha(R/f) for f in ['plan.json','panel.json','baselines.json']+[j+'.json' for j in jobs]})
    report('complete',jobs=len(jobs),manifest=str(R/'complete.json'))
if __name__=='__main__':
    try:main()
    except BaseException:
        report('failed',error=traceback.format_exc()[-1600:]);raise
