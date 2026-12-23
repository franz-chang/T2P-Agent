"""Six-rank SFT timing and gradient validation. Never steps the optimizer."""
import gc, json, time, math
import torch
import torch.distributed as dist
from .shard import stock, balance, check, key
from .delta import switch_rule

class Plan:
    def __init__(self,out):
        self.path=out/'lengths.json'
        self.table=json.loads(self.path.read_text())
    def entry(self,step,batch):
        if str(step) not in self.table:
            self.table=json.loads(self.path.read_text())
        entry=self.table.get(str(step))
        if entry is not None:
            assert key(batch)==entry['key']
            check(batch,entry['shards'])
        return entry

def distribute(plan,step,batch,enable,device,rank):
    if not enable:
        return batch[rank::6]
    if rank==0:
        row=plan.entry(step,batch)
        sh=row['shards'] if row else balance([(1859,5513,527)[m] for m,_ in batch])
        idx=torch.tensor(sh,dtype=torch.long,device=device)
    else:
        idx=torch.empty((6,len(batch)//6),dtype=torch.long,device=device)
    dist.broadcast(idx,src=0)
    sh=idx.tolist()
    check(batch,sh)
    return [batch[i] for i in sh[rank]]

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def panel_step(plan,order,start):
    candidates=[]
    for k in range(start+1,start+26):
        batch=order[(k-1)*24:k*24]
        row=plan.entry(k,batch)
        if not row or len(batch)!=24: continue
        lengths=row['lengths']
        def peak(sh):
            return max(sum(lengths[i] for i in s) for s in sh)
        reduction=1-peak(row['shards'])/peak(stock(24))
        if len(set(m for m,i in batch))==3 and max(lengths)>=5900 and reduction>0:
            candidates.append((abs(reduction-0.18),k))
    return min(candidates)[1] if candidates else start+1

def compare(out,plan,order,start,policy,parameters,optimizer,make_example,sync_grad,device,rank,offload):
    target=out/'decision.json'
    world=dist.get_world_size()
    assert world==6 and start>=350
    if target.exists():
        cfg=json.loads(target.read_text())['selected']
        switch_rule(policy.model,cfg['fast'])
        return cfg
    k=torch.tensor(panel_step(plan,order,start) if rank==0 else 0,device=device)
    dist.broadcast(k,0)
    step=int(k)
    panel=order[(step-1)*24:step*24]
    row=plan.entry(step,panel)
    lengths=row['lengths']
    versions=[p._version for p in parameters]
    optimizer_steps=[float(s['step']) for s in optimizer.state.values()]
    assert optimizer_steps and all(k==start for k in optimizer_steps)
    def log(obj):
        if rank==0: print(json.dumps(dict(perf6=obj)),flush=True)
    def measure(cfg,ids,denom):
        vals=[]
        for j in ids:
            sample=make_example(*panel[j])
            with offload.context(cfg):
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
    def config(name,balanced=False,fast=False,reuse=False):
        return dict(name=name,balanced=balanced,cpu='activations',fast=fast,reuse_head=reuse)
    base=config('original')
    tests=[base,config('balanced',True),config('delta',True,True)]
    policy.model.train()
    log(dict(phase='warmup',checkpoint=start,panel_step=step,lengths=lengths))
    torch.manual_seed(42)
    warm=next(j for j,(m,i) in enumerate(panel) if m==0)
    measure(base,[warm],world)
    sync_grad(parameters,device)
    cleanup()
    records=[]
    ref=None
    while tests:
        cfg=tests.pop(0)
        switch_rule(policy.model,cfg['fast'])
        cleanup()
        offload.bytes_avoided=0
        torch.manual_seed(42+(step-1)*world+rank)
        sh=row['shards'] if cfg['balanced'] else stock(len(panel))
        check(panel,sh)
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
        if oom: cleanup()
        flag=torch.tensor(int(oom),device=device)
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        skipped=bool(flag.item())
        if not skipped: sync_grad(parameters,device)
        torch.cuda.synchronize()
        dt=time.perf_counter()-t
        free,total=torch.cuda.mem_get_info()
        alloc=torch.cuda.max_memory_allocated()
        parts=gather(dict(seconds=dt,work_s=elapsed,loss=values,oom=oom,
                          head_mib_reused=offload.bytes_avoided//2**20,
                          headroom_mib=(free+torch.cuda.memory_reserved()-alloc)//2**20,
                          allocated_mib=alloc//2**20,reserved_mib=torch.cuda.max_memory_reserved()//2**20))
        record=dict(config=cfg,ranks=parts,ok=False,seconds=max(r['seconds'] for r in parts))
        if rank==0 and not skipped:
            vals=sorted(sum((r['loss'] for r in parts),[]))
            assert [j for j,l in vals]==list(range(len(panel)))
            v=[l for j,l in vals]
            mask=[p.grad is not None for p in parameters]
            grads=torch.cat([p.grad.detach().float().view(-1) for p in parameters if p.grad is not None]).cpu().double()
            if ref is None:
                ref=grads
                reference_losses=v
                refmask=mask
            assert mask==refmask
            if torch.isfinite(grads).all() and all(math.isfinite(l) for l in v):
                rel=float((grads-ref).norm()/ref.norm().clamp_min(1e-12))
                cos=float(torch.nn.functional.cosine_similarity(grads,ref,dim=0))
                err=max(abs(a-b) for a,b in zip(reference_losses,v))
                record.update(mean_loss=sum(v)/len(v),max_loss_diff=err,relative_grad_error=rel,cosine=cos)
                record['ok']=err<0.002 and rel<0.03 and cos>0.999 and min(r['headroom_mib'] for r in parts)>1024
            else:
                record['reason']='nonfinite gradient or loss'
                for r in parts:r['loss']=None
            del grads
        if rank==0:
            atomic(out/(cfg['name']+'.json'),record)
            log({k:v for k,v in record.items() if k!='ranks'})
            records.append(record)
        if cfg['name']=='original':
            passed=torch.tensor(int(record['ok']),device=device)
            dist.broadcast(passed,0)
            assert int(passed),'Baseline validation failed'
        if cfg['name']=='delta':
            best=[None]
            if rank==0:
                best[0]=min((r for r in records if r['ok']),key=lambda r:r['seconds'])['config']
            dist.broadcast_object_list(best,0)
            tests.append(config('reuse',best[0]['balanced'],best[0]['fast'],True))
    cleanup()
    assert versions==[p._version for p in parameters]
    assert optimizer_steps==[float(s['step']) for s in optimizer.state.values()]
    if rank==0:
        best=records[0]
        for r in records[1:]:
            if not r['ok'] or (r['config']['reuse_head'] and not sum(p['head_mib_reused'] for p in r['ranks'])):
                continue
            if r['seconds'] < 0.97*best['seconds']: best=r
        decision=dict(checkpoint=start,panel_step=step,examples=panel,lengths=lengths,
                      tests=records,selected=best['config'],optimizer_updates=0)
        atomic(target,decision)
        log(dict(phase='selected',config=best['config'],speedup=records[0]['seconds']/best['seconds']))
    dist.barrier(device_ids=[device.index])
    cfg=json.loads(target.read_text())['selected']
    switch_rule(policy.model,cfg['fast'])
    return cfg
