"""Side-effect-free gradient/time comparisons at a restored SFT checkpoint."""
import gc, json, os, time, math
from pathlib import Path
from contextlib import nullcontext
import torch
import torch.distributed as dist
from .shard import balance, check, key
from .delta import switch_rule

class Plan:
    def __init__(self,out):
        self.path=out/'lengths.json'
        self.table={}
    def lengths(self,step,batch):
        if str(step) not in self.table and self.path.exists():
            self.table=json.loads(self.path.read_text())
        entry=self.table.get(str(step))
        if entry is not None:
            assert key(batch)==entry['key']
            return entry['lengths']
        return [(1859,5513,527)[m] for m,_ in batch]

def shards(batch,lengths,enable):
    result=balance(lengths) if enable else [list(range(k,len(batch),2)) for k in (0,1)]
    check(batch,result)
    return result

def distribute(plan,step,batch,enable,device,rank):
    # One authoritative partition, even if the CPU cache is refreshed mid-step.
    if rank==0:
        sh=shards(batch,plan.lengths(step,batch),enable)
        idx=torch.tensor(sh,dtype=torch.long,device=device)
    else:
        idx=torch.empty((2,len(batch)//2),dtype=torch.long,device=device)
    dist.broadcast(idx,src=0)
    sh=idx.tolist()
    check(batch,sh)
    return [batch[i] for i in sh[rank]]

def offload(cfg,mode):
    if cfg['cpu']=='all' or (cfg['cpu']=='action' and mode==1):
        return torch.autograd.graph.save_on_cpu(pin_memory=True)
    return nullcontext()

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def compare(out,plan,order,start,policy,parameters,optimizer,make_example,synchronize_gradients,device,rank):
    target=out/'decision.json'
    world=dist.get_world_size()
    assert world==2 and start>=75
    if target.exists():
        cfg=json.loads(target.read_text())['selected']
        switch_rule(policy.model,cfg['fast'])
        return cfg
    assert start==75
    step=77
    whole=order[(step-1)*24:step*24]
    panel=whole[:8]
    lengths=plan.lengths(step,whole)[:len(panel)]
    assert [m for m,i in panel]==[1,0,0,0,0,0,1,0],panel
    versions=[p._version for p in parameters]
    optimizer_steps=[float(s['step']) for s in optimizer.state.values()]
    assert optimizer_steps and all(k==start for k in optimizer_steps)
    def log(obj):
        if rank==0:
            print(json.dumps(dict(perf69=obj)),flush=True)
    def measure(cfg,ids,denom):
        vals=[]
        for j in ids:
            m,i=panel[j]
            sample=make_example(m,i)
            with offload(cfg,m):
                loss=policy.supervised_loss(sample)
            (loss/denom).backward()
            vals.append((j,float(loss.detach())))
            del loss
        return vals
    def cleanup():
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    def gather(obj):
        items=[None]*world
        dist.all_gather_object(items,obj)
        return items
    def config(name,balanced,cpu,fast):
        return dict(name=name,balanced=balanced,cpu=cpu,fast=fast)
    base=config('original',False,'all',False)
    tests=[base,config('balanced',True,'all',False),config('resident',True,'none',False)]
    policy.model.train()
    log(dict(phase='warmup',checkpoint=start,panel_step=step,lengths=lengths))
    torch.manual_seed(42)
    measure(base,[rank+1],2)
    synchronize_gradients(parameters,device)
    cleanup()
    records=[]
    ref=None
    while tests:
        cfg=tests.pop(0)
        switch_rule(policy.model,cfg['fast'])
        cleanup()
        torch.manual_seed(42)
        sh=shards(panel,lengths,cfg['balanced'])
        log(dict(phase='timing',config=cfg,shards=sh))
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize()
        t=time.perf_counter()
        oom=False
        values=[]
        try:
            values=measure(cfg,sh[rank],len(panel))
        except torch.OutOfMemoryError:
            oom=True
        elapsed=time.perf_counter()-t
        if oom:
            cleanup()
        flag=torch.tensor(int(oom),device=device)
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        skipped=bool(flag.item())
        if not skipped:
            synchronize_gradients(parameters,device)
        torch.cuda.synchronize()
        dt=time.perf_counter()-t
        parts=gather(dict(seconds=dt,work_s=elapsed,loss=values,oom=oom,
                          allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                          reserved_mib=torch.cuda.max_memory_reserved()//2**20))
        record=dict(config=cfg,ranks=parts,ok=False,seconds=max(r['seconds'] for r in parts))
        if not skipped:
            vals=sorted(sum((r['loss'] for r in parts),[]))
            assert [j for j,l in vals]==list(range(len(panel)))
            v=[l for j,l in vals]
            grads=torch.cat([p.grad.detach().float().view(-1) for p in parameters if p.grad is not None])
            if ref is None:
                ref=grads.clone()
                reference_losses=v
            rel=float((grads-ref).norm()/ref.norm().clamp_min(1e-12))
            cos=float(torch.nn.functional.cosine_similarity(grads,ref,dim=0))
            err=max(abs(a-b) for a,b in zip(reference_losses,v))
            record.update(mean_loss=sum(v)/len(v),max_loss_diff=err,relative_grad_error=rel,cosine=cos)
            record['ok']=all(math.isfinite(l) for l in v) and err<0.002 and rel<0.03 and cos>0.999 and max(r['allocated_mib'] for r in parts)<44500
            del grads
        records.append(record)
        log(record)
        if rank==0:atomic(out/(cfg['name']+'.json'),record)
        if cfg['name']=='original':assert record['ok']
        if cfg['name']=='resident' and not record['ok']:
            tests.append(config('partial',True,'action',False))
        if cfg['name'] in ['partial','resident'] and not tests and os.environ.get('T2P_SKIP_DELTA')!='1':
            safe=min((r for r in records if r['ok'] and r['config']['balanced']),key=lambda r:r['seconds'],default=records[0])
            tests.append(config('delta',safe['config']['balanced'],safe['config']['cpu'],True))
        if cfg['name']=='delta' and cfg['cpu']!='all' and not record['ok']:
            tests.append(config('delta_host',True,'all',True))
    cleanup()
    assert versions==[p._version for p in parameters]
    assert optimizer_steps==[float(s['step']) for s in optimizer.state.values()]
    if rank==0:
        best=min((r for r in records if r['ok']),key=lambda r:r['seconds'])
        decision=dict(checkpoint=start,panel_step=step,examples=panel,lengths=lengths,
                      tests=records,selected=best['config'],optimizer_updates=0)
        atomic(target,decision)
        log(dict(phase='selected',config=best['config'],speedup=records[0]['seconds']/best['seconds']))
    dist.barrier(device_ids=[device.index])
    cfg=json.loads(target.read_text())['selected']
    switch_rule(policy.model,cfg['fast'])
    return cfg
