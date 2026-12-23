import json,random,os,math,statistics
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from perf6.shard import key,balance,stock,check
from perf6.trial import Plan,panel_step
from t2p.protocol import read_rows
w=Path(os.environ['W'])
modes=[]
for i,row in enumerate(read_rows(w/'replay/replay.jsonl')):
    if row["subjective_state"] is not None: modes.append((0,i))
    if row["action"] is not None: modes.append((1,i))
order=sorted(modes)+[(2,i) for _ in range(32) for i in range(39)]
random.Random(42).shuffle(order)
assert len(order)==54810
plan=Plan(w/'sft/perf6')
assert len(plan.table)>=25
sample=panel_step(plan,order,350)
ratio=[]
def diff(lens,sh):
    return max(sum(lens[i] for i in row) for row in sh)
for k,entry in plan.table.items():
    batch=order[(int(k)-1)*24:int(k)*24]
    assert plan.entry(int(k),batch)==entry
    lens=entry['lengths']
    assert balance(lens)==entry['shards']
    ratio.append(diff(lens,entry['shards'])/diff(lens,stock(len(lens))))
assert max(ratio)<=1
assert len(order[-18:])==18 and order[2283*24:]==order[-18:]
rng=random.Random(9)
for n in (18,24):
    for i in range(1000):
        lengths=[rng.randint(1,6144) for _ in range(n)] if i else [40]*n
        result=balance(lengths)
        check(lengths,result)
        assert diff(lengths,result)<=diff(lengths,stock(n))
print(json.dumps(dict(passed=True,validated_batches=len(ratio),random_and_constant_tests=2000,
                      mean_peak_token_reduction=1-statistics.mean(ratio),panel_step=sample,
                      panel_modes=[m for m,i in order[(sample-1)*24:sample*24]],
                      panel_lengths=plan.table[str(sample)]['lengths'])))
