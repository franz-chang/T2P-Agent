from common import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from predict import initialize,pages,infer,torch,r
from transformers import AutoProcessor
import types
preflight()
initialize()
assert not torch.cuda.is_available()
p=r.QwenPolicy.__new__(r.QwenPolicy)
p.processor=AutoProcessor.from_pretrained(str(M),local_files_only=True)
p.device=torch.device('cpu')
p.tokenizer=p.processor.tokenizer
p.code_mode='fixed'
p.max_tokens=6144
p.torch=torch
mem=r.ReplayMemory(list(r.read_rows(W/'replay/replay.jsonl')),seq('replay'),mode='dual-v1')
p.state=lambda x:r.UNKNOWN_STATE
p.sample_states=lambda x,n:[dict(state=r.UNKNOWN_STATE,weight=1.,fallback=True)]
def dist(ctx):
    inp,ids=p._action_inputs(ctx)
    print('processor',len(ids),inp['input_ids'].shape[1],len(ctx['retrieved']))
    n=len(r.click_items(ctx['objective']))
    return [1/len(ids)]*len(ids),[1/n]*n
p.distributions=dist
for kind in ['bert4rec','val','four','sasrec','gru4rec']:
    row=rows_for(kind)[0]
    for k,x in enumerate(pages(row,kind)):
        v=infer(p,mem,x,kind,None if kind=='four' else row[1],42,{} if kind=='val' else None)
        assert len(v['ids'])==(4 if kind=='four' else 8)
print('CPU_INPUT_CHECK_OK')
from interventions import donors,perturb
from metrics import paired,extract,summary
rows=rows_for('test')
ds=donors(rows)
assert all(j==ds[l,k] and rows[j][1]!=rows[l][1] for (j,k),l in ds.items())
x=next(pages(rows[0],'bert4rec'))
v=infer(p,mem,x,'bert4rec',rows[0][1],42)
modified=perturb(p,mem,x,rows[0][1],v,None)
assert {'swap','rotate','memory_off'} <= modified.keys()
def fake(j):
    return [dict(ids=rows[j][4]['bert4rec'][8*k:8*k+8],prob=[.125]*8,act=[1/n]*n) for k,n in enumerate([9,9,8])]
d,_=extract(rows,label('test'),'bert4rec',fake)
assert paired(d,d)['delta_nll']==0 and summary(d)['fixed']['pages']==read(A/'expected.json')['test_visible']
print('CPU_PIPELINE_CHECK_OK')
