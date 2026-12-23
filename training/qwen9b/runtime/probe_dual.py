"""Warm adapter memory check. No optimizer step or change to saved weights."""
import json,os,torch,sys
from pathlib import Path
from scripts.run import QwenPolicy,read_rows,examples
from prepare import CachedMemory
w=Path(__file__).resolve().parents[1]
budget=int(sys.argv[1])
assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES'] in (w/'gpus.txt').read_text().splitlines()
policy=QwenPolicy(str(w.parent/'Qwen3.5-9B'),w/'init',trainable=True,max_tokens=budget)
assert policy.code_mode=='fixed'
mem=CachedMemory(w)
seen=0
longest=0
for sample in examples(read_rows(w/'replay/replay.jsonl'),[],mem,5):
    if sample['mode']!='action':continue
    enc,_=policy._action_inputs(sample['context'])
    n=enc['input_ids'].shape[-1]
    if n>longest:longest,best=n,sample
    seen+=1
    if seen==40:break
assert seen==40 and best['context']['retrieved']
try:
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        loss=policy.supervised_loss(best)
    loss.backward()
    grads=[p.grad for p in policy.model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.count_nonzero() for g in grads)
    torch.cuda.synchronize()
    result=dict(ok=True,loss=loss.item(),length=longest,peak_mb=torch.cuda.max_memory_reserved()//2**20,windows=len(best['context']['retrieved']))
except torch.OutOfMemoryError:
    result=dict(ok=False,reason='CUDA OOM')
print(result,flush=True)
(w/f'probe_{budget}.json').write_text(json.dumps(result))
