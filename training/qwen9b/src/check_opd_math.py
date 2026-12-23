"""Check two-way sharding including a partial final batch against the serial optimizer, on CPU."""
import os
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
from pathlib import Path
import ast, random
from types import SimpleNamespace
import parallel as p
import torch
import torch.distributed as dist
from train_sft import synchronize_gradients

class Toy:
    def __init__(self):
        self.torch=torch
        self.device=torch.device('cpu')
        self.model=torch.nn.Linear(2,3,bias=False)
    def click_logits(self,c):
        return self.model(torch.tensor(c['state']))
    def supervised_loss(self, row):
        return (self.model(torch.tensor(row))**2).mean()

tree=ast.parse((p.P/'train_opd.py').read_text())
fn=next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='loss')
rank=int(os.environ['LOCAL_RANK'])
dist.init_process_group('gloo')
torch.manual_seed(47)
policy=Toy()
serial=Toy()
serial.model.load_state_dict(policy.model.state_dict())
args=SimpleNamespace(epochs=1,learning_rate=1e-5,grad_accum=8)
supervised=[[1.,0.],[0.,1.],[.5,-.5]]
rows=[dict(context={'objective':{}},state_candidates=[{'state':[x/10,1.],'retrieved':[]},{'state':[1.,-1.],'retrieved':[]}],target_state_weights=[.3,.7],target_conditional_clicks=[[.2,.2,.6],[.75,.15,.10]]) for x in range(17)]
expected=p.r.optimize_opd(serial,rows,supervised,args,random.Random(43),0.,.1)
ns=dict(torch=torch,policy=policy,eta=0.,replay_weight=.1)
exec(compile(ast.Module(body=[fn],type_ignores=[]),'opd_terms','exec'),ns)
rng=random.Random(43)
order=list(range(len(rows)))
rng.shuffle(order)
pairs=[(rows[i],rng.choice(supervised)) for i in order]
params=list(policy.model.parameters())
optimizer=torch.optim.AdamW(params,lr=args.learning_rate)
total=torch.zeros((),dtype=torch.float64)
for step,j in enumerate(range(0,len(pairs),8),1):
    batch=pairs[j:j+8]
    optimizer.zero_grad(set_to_none=True)
    for item in batch[rank::2]:
        for term in ns['loss'](*item):
            (term/len(batch)).backward()
            total+=term.detach().double()/len(batch)
    synchronize_gradients(params,policy.device)
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    optimizer.step()
dist.all_reduce(total)
assert step == expected['updates'] == 3
assert abs(total.item()/step - expected['mean_loss']) < 1e-7
torch.testing.assert_close(serial.model.weight,policy.model.weight,rtol=0,atol=1e-7)
print('CPU equivalence OK',rank,'steps',step,'mean loss',total.item()/step,'max delta',(serial.model.weight-policy.model.weight).abs().max().item())
dist.destroy_process_group()
