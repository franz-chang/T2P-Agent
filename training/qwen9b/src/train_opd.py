"""Synchronous two-replica OPD with the same target and replay draws as the 4B run."""
import os
import sys
import random
from datetime import timedelta

rank = int(os.environ['LOCAL_RANK'])
devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
assert int(os.environ['WORLD_SIZE']) == len(devices) == 2 and rank == int(os.environ['RANK'])
os.environ['CUDA_VISIBLE_DEVICES'] = devices[rank]
import parallel as p
import torch
import torch.distributed as dist
from prepare import CachedMemory
from train_sft import synchronize_gradients


def train(n):
    assert devices == (p.W / 'gpus.txt').read_text().splitlines()
    assert 1 <= n <= 4 and p.A.grad_accum == 8 and p.A.epochs == 1
    f = p.folder(n)
    dest = f / 'adapter'
    if (dest / 'fit_result.json').exists():
        if rank == 0:
            p.put(f / 'main.json', p.r.read_json(dest / 'fit_result.json'))
        return
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', timeout=timedelta(minutes=60))
    plan = p.r.read_json(f / 'plan.json')
    assert plan['selection_sha256'] == p.digest(f / 'selected.jsonl')
    assert plan['snapshot_sha256'] == p.digest(p.adapter(n) / 'adapter_model.safetensors')
    selected = list(p.r.read_rows(f / 'selected.jsonl'))
    assert len(selected) == plan['selected'] > 0
    splits, feed, rows, mem = p.load_data(True)
    reflections = list(p.r.read_rows(p.W / 'replay/reflections.jsonl'))
    assert all(x.get('split') == 'replay' and x['user'] in splits['replay'] for x in reflections)
    supervised = list(p.r.examples(rows, reflections, CachedMemory(p.W), 5))
    assert len(supervised) == 39153 + 14409 + 39
    seed = 42 + n
    torch.manual_seed(seed)
    policy = p.r.QwenPolicy(str(p.M), p.adapter(n), trainable=True, max_tokens=p.budget)
    eta, replay_weight = 0., p.A.replay_weight
    params = [t for t in policy.model.parameters() if t.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=p.A.learning_rate)
    rng = random.Random(seed)
    order = list(range(len(selected)))
    rng.shuffle(order)
    pairs = [(selected[i], rng.choice(supervised)) for i in order]
    policy.model.train()

    def loss(row, replay_example):
        objective = row["context"]["objective"]
        candidates = row["state_candidates"]
        for index, candidate in enumerate(candidates):
            weight = row["target_state_weights"][index]
            if len(candidates) > 1 and eta:
                yield eta * weight * policy.supervised_loss(
                    {"mode": "state", "objective": objective, "target": candidate["state"]},
                    reduction="sum")
            context = {"objective": objective, "state": candidate["state"],
                       "retrieved": candidate["retrieved"], "memory_mode": candidate.get("memory_mode","legacy")}
            logits = policy.click_logits(context)
            q = torch.tensor(row["target_conditional_clicks"][index], device=logits.device, dtype=logits.dtype)
            yield weight * torch.nn.functional.kl_div(logits.log_softmax(0), q, reduction="sum")
        yield replay_weight * policy.supervised_loss(replay_example)

    total = torch.zeros((), device=policy.device, dtype=torch.float64)
    for step, base in enumerate(range(0, len(pairs), p.A.grad_accum), 1):
        batch = pairs[base:base+p.A.grad_accum]
        optimizer.zero_grad(set_to_none=True)
        for row, replay_example in batch[rank::2]:
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                for term in loss(row, replay_example):
                    if not torch.isfinite(term).item():
                        raise FloatingPointError(f'Nonfinite OPD term on rank {rank}, step {step}')
                    (term / len(batch)).backward()
                    total += term.detach().double() / len(batch)
        synchronize_gradients(params, policy.device)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            p.say(stage='opd_update', round=n, updates=step, pages=min(base+len(batch),len(pairs)))
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    dist.destroy_process_group()
    if rank:
        return
    stats = dict(updates=step, mean_loss=total.item()/step)
    policy.model.eval()
    torch.manual_seed(42)
    val = p.r.validate_refs(p.refs['validation'], splits['val'])
    metrics = p.r.validate_policy(policy, splits['val'], val, feed, mem, 5, 3)
    tmp = f / ('.adapter-work-' + str(os.getpid()))
    policy.save(tmp)
    p.put(tmp / 't2p_v2.json', p.r.read_json(p.S / 't2p_v2.json'))
    changed = p.digest(tmp/'adapter_model.safetensors') != plan['snapshot_sha256']
    assert changed
    choice = [eta, replay_weight]
    result = dict(**stats, selected=choice, validation=metrics, adapter=str(dest),
                  validation_candidates=[dict(choice=choice,training=stats,validation=metrics)],
                  target_pages=len(selected), replicas=2, weights_changed=changed,
                  multi_state_target_pages=sum(len(row['state_candidates'])>1 for row in selected),
                  epochs=1, grad_accum=p.A.grad_accum, seed=seed)
    p.put(tmp / 'fit_result.json', result)
    tmp.rename(dest)
    p.put(f / 'main.json', result)
    p.say(stage='trained', round=n, **stats)


if __name__ == '__main__':
    train(int(sys.argv[1]))
