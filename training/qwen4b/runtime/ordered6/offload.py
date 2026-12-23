"""Keep only immutable storage aliases of the already resident vocabulary head.
All activations and temporary casts still go through pinned CPU offload.
"""
import torch

class Offload:
    def __init__(self, model):
        self.weight=model.get_output_embeddings().weight
        self.bytes_avoided=0

    def context(self, cfg):
        base=torch.autograd.graph.save_on_cpu(pin_memory=True)
        if not cfg['reuse_head']:
            return base
        weight=self.weight
        assert not weight.requires_grad and weight.is_cuda and weight.numel()
        storage=weight.untyped_storage().data_ptr()
        def pack(t):
            if (not t.requires_grad and t.device==weight.device and t.dtype==weight.dtype
                    and t.numel()==weight.numel() and t.layout==torch.strided
                    and t.untyped_storage().data_ptr()==storage):
                self.bytes_avoided+=t.numel()*t.element_size()
                return True,(t.detach(),t._version)
            return False,base.pack_hook(t)
        def unpack(pair):
            resident,data=pair
            if not resident: return base.unpack_hook(data)
            t,version=data
            if t._version!=version: raise RuntimeError("Frozen head modified before backward")
            return t
        return torch.autograd.graph.saved_tensors_hooks(pack,unpack)
