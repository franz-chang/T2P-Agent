import torch, json, time, os, sys
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as baseline
from ordered6.delta import chunk_rule as fast
gpu = '--gpu' in sys.argv
if gpu:
    assert os.environ['CUDA_VISIBLE_DEVICES'] in open(os.environ['W']+'/six-gpus.txt').read().splitlines()
else:
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
device = torch.device('cuda:0' if gpu else 'cpu')
torch.manual_seed(127)
def sync():
    if gpu: torch.cuda.synchronize()
def run(length,heads,dtype):
    shape=(1,length,heads)
    data=[torch.randn(*shape,128,device=device,dtype=dtype) for _ in range(3)]
    data += [-torch.rand(*shape,device=device)*1.5,torch.rand(*shape,device=device,dtype=dtype)]
    upstream=torch.randn_like(data[2])
    def calc(fn):
        x=[a.detach().requires_grad_(True) for a in data]
        sync(); begin=time.perf_counter()
        out,end=fn(*x,use_qk_l2norm_in_kernel=True)
        assert end is None
        grads=torch.autograd.grad(out,x,upstream)
        sync()
        return (out.detach(),*grads),time.perf_counter()-begin
    a,ta=calc(baseline)
    b,tb=calc(fast)
    assert torch.equal(a[0],b[0])
    errs=[((u.float()-v.float()).norm()/u.float().norm().clamp_min(1e-8)).item() for u,v in zip(a,b)]
    print(json.dumps(dict(n=length,heads=heads,dtype=str(dtype),reference_s=ta,fast_s=tb,relative_l2=errs)),flush=True)
    assert all(e < (0.002 if dtype==torch.float16 else 1.e-5) for e in errs)
for n in (1,63,64,65,127,257,1947,6141):
    run(n,32 if gpu and n>=1947 else 2,torch.float32)
if gpu:
    for n in (1923,5513,6144):
        run(n,32,torch.float16)
