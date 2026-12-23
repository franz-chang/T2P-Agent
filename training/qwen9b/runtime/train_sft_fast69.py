"""Exact example-weighted joint SFT across two replica GPUs."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from scripts.run import examples
from t2p.policy import QwenPolicy
from t2p.protocol import ReplayMemory, read_json, read_rows, write_json


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synchronize_gradients(parameters, device):
    active = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=device)
    dist.all_reduce(active, op=dist.ReduceOp.MAX)
    buckets = defaultdict(list)
    for enabled, p in zip(active.tolist(), parameters):
        if enabled:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            buckets[p.grad.dtype].append(p.grad)
    for bucket in buckets.values():
        combined = torch.cat([grad.reshape(-1) for grad in bucket])
        dist.all_reduce(combined, op=dist.ReduceOp.SUM)
        for grad, value in zip(bucket, combined.split([grad.numel() for grad in bucket])):
            grad.copy_(value.reshape_as(grad))


def train(args):
    rank = int(os.environ["RANK"])
    device_index = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != args.replicas or torch.cuda.device_count() != 2:
        raise ValueError("Expected two visible GPUs and the configured number of replicas")
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    root = args.work
    output = root / "sft"
    output.mkdir(exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    replay = root / "replay"
    dataset = root / "runtime/artifacts/stage1_glm/data"
    users = read_json(dataset / "replay_sequences.json")
    rows = list(read_rows(replay / "replay.jsonl"))
    reflections = list(read_rows(replay / "reflections.jsonl"))
    from prepare import CachedMemory
    memory = CachedMemory(root)
    init = root / "init"
    warm = file_sha256(init / "adapter_model.safetensors")
    assert warm == os.environ['T2P_INIT_SHA256']
    assert len(memory.rows) == 14409

    order = [(0, i) for i, row in enumerate(rows) if row["subjective_state"] is not None]
    order.extend((1, i) for i, row in enumerate(rows) if row["action"] is not None)
    order.extend((2, i) for _ in range(args.reflection_repeats) for i in range(len(reflections)))
    random.Random(args.seed).shuffle(order)
    modes = ("state", "action", "reflection")
    batch_size = args.accumulation * world
    assert batch_size==24
    total_updates = math.ceil(len(order) / batch_size)
    provenance = {**read_json(replay / "manifest.json")["provenance"],
                  "replay_sha256": file_sha256(replay / "replay.jsonl")}
    adapter_metadata = {"protocol": "t2p-v2", "memory_mode":"dual-v1","warm_start_sha256":warm, "rag_k": 5, "provenance": provenance}
    schedule = {"warm_start_sha256":warm,"memory_mode":"dual-v1","seed": args.seed, "epochs": 1, "gpu_count": world, "replicas": world, "global_batch_size": batch_size,
                "reflection_repeats": args.reflection_repeats, "learning_rate": args.learning_rate,
                "input_provenance": provenance, "reflection_sha256": file_sha256(replay / "reflections.jsonl"),
                "model": str(args.model), "max_tokens": args.max_tokens}
    saved_config = output / "schedule.json"
    if rank == 0 and not saved_config.exists():
        write_json(saved_config, schedule)
    dist.barrier(device_ids=[device_index])
    if read_json(saved_config) != schedule:
        raise ValueError("Attempted to resume SFT with a different schedule")

    checkpoints = sorted(p for p in (output / "checkpoints").glob("step_*") if (p / "optimizer.pt").is_file())
    checkpoint = checkpoints[-1] if checkpoints else None
    torch.manual_seed(args.seed)
    policy = QwenPolicy(str(args.model), checkpoint / "adapter" if checkpoint else init,
                        trainable=True, max_tokens=args.max_tokens)
    parameters = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    start = 0
    cumulative = torch.zeros((2, len(modes)), dtype=torch.float64, device=device)
    if checkpoint is not None:
        saved = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["updates"]
        cumulative.copy_(saved["cumulative"].to(device))
    if rank == 0:
        print(json.dumps({"stage": "sft", "status": "training", "updates": start,
                          "total_updates": total_updates, "examples": len(order),
                          "examples_by_mode": dict(Counter(modes[mode] for mode, _ in order)),
                          "devices": os.environ["CUDA_VISIBLE_DEVICES"]}), flush=True)

    def save_checkpoint(step):
        if rank != 0:
            return
        destination = output / "checkpoints" / f"step_{step:06d}"
        pending = output / "checkpoints" / f".writing_{step:06d}_{os.getpid()}"
        pending.mkdir()
        policy.save(pending / "adapter")
        write_json(pending / "adapter" / "t2p_v2.json", adapter_metadata)
        torch.save({"updates": step, "cumulative": cumulative.cpu(),
                    "optimizer": optimizer.state_dict()}, pending / "optimizer.pt")
        pending.rename(destination)

    from perf69.trial import Plan,compare,offload,distribute
    def prepare_one(mode,row_number):
        if mode==2:
            return next(examples((), [reflections[row_number]], memory, 5))
        items=examples([rows[row_number]], (), memory, 5)
        return next(value for value in items if value["mode"] == modes[mode])
    out=output/"perf69"
    out.mkdir(exist_ok=True)
    plan=Plan(out)
    cfg=compare(out,plan,order,start,policy,parameters,optimizer,prepare_one,
                synchronize_gradients,device,rank)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier(device_ids=[device_index])
    started = time.monotonic()
    policy.model.train()
    print(json.dumps(dict(rank=rank,device=device_index,replicas=world,resume_at=start,accumulation=args.accumulation)),flush=True)
    for i in range(start, total_updates):
        step_start = time.monotonic()
        all_examples = order[i * batch_size:(i + 1) * batch_size]
        optimizer.zero_grad(set_to_none=True)
        stats = torch.zeros_like(cumulative)
        torch.manual_seed(args.seed + i * world + rank)
        assigned = distribute(plan,i+1,all_examples,cfg["balanced"],device,rank)
        for mode, row_number in assigned:
            if mode == 2:
                example = next(examples((), [reflections[row_number]], memory, 5))
            else:
                items = examples([rows[row_number]], (), memory, 5)
                example = next(value for value in items if value["mode"] == modes[mode])
            try:
                with offload(cfg,mode):
                    loss = policy.supervised_loss(example)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {i + 1}, rank {rank}, mode {modes[mode]}")
                (loss / len(all_examples)).backward()
            except torch.OutOfMemoryError as error:
                raise RuntimeError(f"OOM at step {i + 1}, rank {rank}, mode {modes[mode]}, row {row_number}") from error
            if i==start:
                print(json.dumps(dict(rank=rank,step=i+1,microbatch=1+sum(int(x) for x in stats[1].tolist()),mode=modes[mode],loss=loss.item(),peak_mib=torch.cuda.max_memory_reserved()//2**20)),flush=True)
            stats[0, mode] += loss.detach().to(device=device, dtype=torch.float64)
            stats[1, mode] += 1
        if world > 1:
            synchronize_gradients(parameters, device)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        cumulative += stats
        step = i + 1
        if step<=start+5:
            torch.cuda.synchronize()
            print(json.dumps(dict(perf_rank=rank,step=step,seconds=time.monotonic()-step_start,
                peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20)),flush=True)
        if rank == 0 and (step <= start+5 or step % 5 == 0 or step == total_updates):
            processed = min(step * batch_size, len(order))
            report = {"stage": "sft", "start_step":start, "updates": step, "total_updates": total_updates,
                      "examples": processed, "total_examples": len(order),
                      "step_loss":float(stats[0].sum()/stats[1].sum()), "mean_loss": float(cumulative[0].sum() / cumulative[1].sum()),
                      "loss_by_mode": {mode: float(cumulative[0, j] / cumulative[1, j])
                                       for j, mode in enumerate(modes) if cumulative[1, j] > 0},
                      "optimization":cfg, "step_seconds":time.monotonic()-step_start,
                      "elapsed_seconds_this_launch": time.monotonic() - started}
            print(json.dumps(report), flush=True)
            pending = output / ".progress.pending"
            write_json(pending, report)
            pending.replace(output / "progress.json")
        if step in (start+1,start+5) or step % args.checkpoint_interval == 0 or step == total_updates:
            save_checkpoint(step)
            dist.barrier(device_ids=[device_index])
    if rank == 0:
        destination = output / "adapter"
        if not destination.exists():
            pending = output / f".final_adapter_{os.getpid()}"
            policy.save(pending)
            write_json(pending / "t2p_v2.json", adapter_metadata)
            pending.rename(destination)
        write_json(output / "manifest.json", {
            **schedule, "adapter": str(destination), "updates": total_updates,
            "examples": len(order), "examples_by_mode": dict(Counter(modes[mode] for mode, _ in order)),
            "mean_loss": float(cumulative[0].sum() / cumulative[1].sum())})
    dist.barrier(device_ids=[device_index])
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--accumulation", default=12, type=int)
    p.add_argument("--learning-rate", default=2e-4, type=float)
    p.add_argument("--reflection-repeats", default=32, type=int)
    p.add_argument("--max-tokens", default=4096, type=int)
    p.add_argument("--replicas", default=2, choices=(2,), type=int)
    p.add_argument("--checkpoint-interval", default=100, type=int)
    train(p.parse_args())
