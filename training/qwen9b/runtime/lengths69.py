"""Measure actual lengths on CPU only. The trainer uses only position permutations."""
import os,random,statistics as st,json,time
from pathlib import Path
from collections import Counter
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from t2p.policy import QwenPolicy,STATE_INSTRUCTION,REFLECTION_INSTRUCTION,dumps,reflect_payload
from scripts.run import examples,read_rows
from prepare import CachedMemory
import torch
from transformers import AutoProcessor
w=Path(os.environ['W'])
p=QwenPolicy.__new__(QwenPolicy)
p.processor=AutoProcessor.from_pretrained(str(w.parent/'Qwen3.5-9B'),local_files_only=True)
p.device=torch.device('cpu')
p.tokenizer=p.processor.tokenizer
p.max_tokens=6144
p.code_mode='fixed'
memory=CachedMemory(w)
refs=list(read_rows(w/'replay/reflections.jsonl'))

from perf69.shard import key,balance,check
rows=list(read_rows(w/'replay/replay.jsonl'))
order=[(0,i) for i,r in enumerate(rows) if r['subjective_state'] is not None]
order.extend((1,i) for i,r in enumerate(rows) if r['action'] is not None)
order.extend((2,i) for _ in range(32) for i in range(len(refs)))
random.Random(42).shuffle(order)
assert len(order)==54810
def length(m,i):
    if m==2:
        sample=next(examples((),[refs[i]],memory,5))
    else:
        sample=next(s for s in examples([rows[i]],(),memory,5) if s['mode']==('state','action')[m])
    if m==1:
        return p._action_inputs(sample['context'])[0]['input_ids'].shape[1]
    a=len(p.tokenizer.encode(dumps(sample['target']),add_special_tokens=False))+1
    if m==0:
        z=p._encode_objective(STATE_INSTRUCTION,sample['objective'],sample['target'].get('evidence_ids',[]),reserve_tokens=a)
    else:
        z=p._encode(REFLECTION_INSTRUCTION,reflect_payload(sample['trajectory']),reserve_tokens=a)
    return z['input_ids'].shape[1]+a
out=w/'sft'/'perf69'
out.mkdir(exist_ok=True)
t=time.monotonic()
cache={}
plan={}
for step in [*range(76,2285),*range(1,76)]:
    batch=order[(step-1)*24:step*24]
    lengths=[]
    for k in batch:
        if k not in cache: cache[k]=length(*k)
        lengths.append(cache[k])
    assert 0<min(lengths)<=max(lengths)<=6144
    shards=balance(lengths)
    check(batch,shards)
    plan[str(step)]=dict(key=key(batch),lengths=lengths,shards=shards)
    if step in [78,80,75,2284] or step%50==0:
        tmp=out/'lengths.tmp'
        tmp.write_text(json.dumps(plan))
        tmp.replace(out/'lengths.json')
        print(step,len(plan),round(time.monotonic()-t,2),flush=True)
