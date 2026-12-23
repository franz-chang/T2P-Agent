import sys,os,fcntl,subprocess,time,json,math,traceback
from pathlib import Path
D=Path(__file__).resolve().parent
W=D.parent
check=sys.argv[1:]==['--check']
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
if not check:
    lock=(W/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (W/'controller.pid').write_text(str(os.getpid()))
import parallel6 as p
read=p.r.read_json
ids=(W/'six-gpus.txt').read_text().splitlines()
assert len(ids)==len(set(ids))==6
def report(stage,**kw):
    data=dict(stage=stage,pid=os.getpid(),time=time.strftime('%F %T'),gpus=[0,1,2,3,4,5],**kw)
    p.say(**data)
    if not check:p.put(W/'status.json',data)
def gpu():
    s=subprocess.check_output(['nvidia-smi','-i','0,1,2,3,4,5','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    x=[l.replace(' ','').split(',') for l in s.splitlines()]
    assert [a[1] for a in x]==ids and [int(a[0]) for a in x]==[0,1,2,3,4,5]
    return [int(a[2]) for a in x]
def verify():
    cfg=read(W/'source.json')
    assert p.digest(W/'replay/replay.jsonl')==cfg['input_provenance']['replay_sha256']
    assert p.digest(W/'replay/reflections.jsonl')==cfg['reflection_sha256']
    assert p.digest(p.F/'prior/m1_gru.pt')==cfg['input_provenance']['prior_sha256']
    assert p.digest(p.O/'comparison_prefixes.json')==os.environ['T2P_PREFIXES_SHA256']
    p.load_data()
    assert weights(W/'init')[0]==os.environ['T2P_INIT_SHA256']
    assert cfg["model"]==str(p.M)
    assert read(W/'init/t2p_v2.json')['rag_k']==5
    from transformers import AutoProcessor
    from peft import PeftModel
    from bitsandbytes import __version__
    AutoProcessor.from_pretrained(str(p.M),local_files_only=True)
    health=p.r.WebSimSession(**cfg['input_provenance']['websim']).request('/health')
    assert 'bert4rec' in health['datasets']['ml1m']['available_models']
    report('data_verified',memory=gpu(),examples=cfg['examples_by_mode'])
def weights(a,prev=None):
    import torch
    from safetensors.torch import load_file
    assert read(a/'t2p_v2.json')['provenance']==read(W/'source.json')['input_provenance']
    assert read(a/'adapter_config.json')['base_model_name_or_path']==str(p.M)
    f=a/'adapter_model.safetensors'
    x=load_file(str(f),device='cpu')
    assert x and all('language_model.layers.' in k and t.numel() and torch.isfinite(t).all().item() for k,t in x.items())
    diff=None
    if prev:
        y=load_file(str(prev/f.name),device='cpu')
        assert x.keys()==y.keys() and all(x[k].shape==y[k].shape for k in x)
        diff=sum(not torch.equal(v,y[k]) for k,v in x.items())
        assert diff>0,'no changed tensors'
    return p.digest(f),diff
def run(stage,commands,masks):
    assert len(masks)==len(commands)
    while max(gpu())>1536:
        report('waiting_for_free_gpus',next_stage=stage,memory=gpu())
        time.sleep(60)
    procs=[]
    for i,(cmd,mask) in enumerate(zip(commands,masks,strict=True)):
        assert set(mask.split(','))<=set(ids)
        with (W/'logs'/f'{stage}_{i}.log').open('a') as log:
            procs.append(subprocess.Popen([sys.executable,'-u',*cmd],env=dict(os.environ,CUDA_VISIBLE_DEVICES=mask),
                cwd=W/'runtime',stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),)))
    report(stage,workers=[x.pid for x in procs])
    rc=[x.wait() for x in procs]
    if any(rc):raise RuntimeError((stage,rc))
def train():
    while not (W/'prepared.json').exists():
        pid=int((W/'prepare.pid').read_text())
        if not Path(f'/proc/{pid}').exists():
            raise RuntimeError("Check logs/prepare.log")
        report("preparing_dual_memory",prepare_pid=pid)
        time.sleep(15)
    ready=read(W/'prepared.json')
    assert ready["counts"]==dict(state=39153,action=14409,reflection=39)
    assert ready["memory_mode"]=="dual-v1"
    report("memory_ready",allocation=ready["allocation"])
    if not (W/'budget.json').exists():
        for budget in [8192,6144,4096]:
            run(f'probe_{budget}',[['probe_dual.py',str(budget)]],[ids[0]])
            diag=read(W/f'probe_{budget}.json')
            if diag["ok"] and diag["peak_mb"]<21200:
                p.put(W/'budget.json',dict(max_tokens=budget,probe=diag))
                break
        else:raise RuntimeError('GPU memory check failed for all budgets')
    budget=read(W/'budget.json')['max_tokens']
    assert budget in (8192,6144,4096)
    if not (W/'sft/manifest.json').exists():
        cmd=['-m','torch.distributed.run','--standalone','--nproc-per-node=6','train_sft_six.py','--work',str(W),
             '--model',str(p.M),'--replicas','6','--accumulation','4','--max-tokens',str(budget),'--checkpoint-interval','25']
        masks=[','.join(ids[3:]+ids[:3])]
        cmd[cmd.index('train_sft_six.py')]='train_sft_fast6.py'
        fallback=W/'sft/ordered6/fallback.json'
        if fallback.exists():
            run('sft',[cmd],masks)
        else:
            fast=cmd.copy()
            fast[fast.index('train_sft_fast6.py')]='train_sft_ordered6.py'
            try:
                run('sft',[fast],masks)
            except RuntimeError as err:
                reason=dict(error=str(err),time=time.strftime('%F %T'))
                p.put(fallback,reason)
                report('reverting_sft_implementation',reason=reason)
                run('sft',[cmd],masks)
    m=read(W/'sft/manifest.json')
    z=read(W/'sft/progress.json')
    assert m['replicas']==m['gpu_count']==6 and m['global_batch_size']==24
    assert m['updates']==z['updates']==z['total_updates']==2284 and m['examples']==z['examples']==54810
    assert m['examples_by_mode']==read(W/'source.json')['examples_by_mode'] and math.isfinite(m['mean_loss'])
    assert m['adapter']==str(p.S) and m['model']==str(p.M)
    assert read(p.S/'t2p_v2.json')['memory_mode']=='dual-v1'
    sha,_=weights(p.S,W/'init')
    assert weights(W/'sft/checkpoints/step_002284/adapter')[0]==sha
    report('sft_complete',sha=sha,loss=m['mean_loss'])
    return sha
def rounds(sha):
    panel=[]
    if not (p.O/'sft_val.json').exists():
        run('sft_validation',[[str(D/'parallel6.py'),'1','validate','0']],[ids[1]])
    val=read(p.O/'sft_val.json')
    options=[(val,str(p.S))]
    allstats=[]
    for n in range(1,5):
        f=p.folder(n)
        f.mkdir(exist_ok=True)
        src=f/'source.json'
        key=dict(round=n,sha=sha,adapter=str(p.adapter(n)),refs=p.digest(p.O/'comparison_prefixes.json'))
        if not src.exists():p.put(src,key)
        assert read(src)==key and weights(p.adapter(n))[0]==sha
        for kind in ['rollout','calibration']:
            todo=[('rollout',i) for i in range(100)] if kind=='rollout' else p.jobs(n)
            if not all(p.cache(n,k,i).is_file() for k,i in todo):
                run(f'r{n}_{kind}',[[str(D/'parallel6.py'),str(n),kind,str(i)] for i in range(6)],ids)
            if kind=='rollout':p.merge_rollouts(n)
        tr,rep,ov,panel,sel,_=p.targets_for(n,panel)
        p.put(f/'panel.json',panel)
        p.put(f/'overview.json',ov)
        plan=dict(selected=len(sel),selection_sha256=p.digest(f/'selected.jsonl'),snapshot_sha256=sha)
        if (f/'plan.json').exists():assert read(f/'plan.json')==plan
        else:p.put(f/'plan.json',plan)
        if sel:
            assert ov['accepted_rules']>0
            if not (f/'main.json').is_file():
                run(f'r{n}_train',[[str(D/'parallel6.py'),str(n),'train','0']],[ids[1]])
            stats=read(f/'main.json')
            assert stats==read(f/'adapter/fit_result.json') and stats['weights_changed']
            assert stats['updates']==math.ceil(len(sel)/8) and stats['target_pages']==len(sel)
            assert stats['selected']==[0.,.1] and math.isfinite(stats['mean_loss'])
            out=f/'adapter'
            sha,changed=weights(out,p.adapter(n))
            assert sha!=plan['snapshot_sha256']
            val=stats['validation']
            options.append((val,str(out)))
        else:
            out=p.adapter(n)
            stats=dict(updates=0,mean_loss=None,skipped='no eligible calibrated targets',validation=val)
            changed=0
        manifest=dict(**ov,**plan,adapter_sha256=sha,changed_tensors=changed,fit=stats,output_adapter=str(out))
        p.put(f/'manifest.json',manifest)
        p.put(f/'diagnostics.json',p.r.rollout_diagnostics(tr,rep,sel,trained=bool(sel)))
        allstats.append(manifest)
        report(f'r{n}_verified' if sel else f'r{n}_skipped',updates=stats['updates'],loss=stats['mean_loss'],sha=sha,changed=changed,**ov)
    valid=[(v['next_item_nll'],path) for v,path in options if v.get('legal_action_rate')==1 and v.get('visible_targets',0)>0 and v.get('next_item_nll') is not None and math.isfinite(v['next_item_nll'])]
    assert valid,'no valid model on validation users'
    best,path=min(valid,key=lambda z:z[0])
    result=dict(final_adapter=path,validation_nll=best,round2_adapter=allstats[1]['output_adapter'],rounds=allstats,total_updates=sum(x['fit']['updates'] for x in allstats))
    p.put(p.O/'manifest.json',result)
    report('complete' if all(x['fit']['updates'] for x in allstats) else 'complete_with_skips',adapter=path,updates=result['total_updates'])
try:
    verify()
    if not check:rounds(train())
except BaseException:
    report('failed',error=traceback.format_exc()[-1600:])
    raise
