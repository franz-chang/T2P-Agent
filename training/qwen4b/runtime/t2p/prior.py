"""GRU next-item prior M1. User IDs are never model features."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn


class GRUPrior(nn.Module):
    def __init__(self, n_items, dim=128):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, n_items + 1)

    def forward(self, histories):
        lengths = histories.ne(0).sum(1).clamp(min=1)
        embedded = self.embedding(histories)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        logits = self.head(hidden[-1])
        logits[:, 0] = -1e9
        return logits


def examples(sequences, vocab, max_len):
    for seq in sequences.values():
        ids = [vocab.get(item, 0) for item in seq]
        for t in range(1, len(ids)):
            if ids[t]:
                yield ids[max(0, t - max_len):t], ids[t]


def sequence_fingerprint(sequences):
    return hashlib.sha256(json.dumps(sequences, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def batchify(rows, max_len, device):
    x = torch.zeros((len(rows), max_len), dtype=torch.long)
    y = torch.tensor([r[1] for r in rows], dtype=torch.long)
    for j, (history, _) in enumerate(rows):
        x[j, :len(history)] = torch.tensor(history)
    return x.to(device), y.to(device)


def train(data, out, epochs=3, batch_size=512, max_len=50, dim=128, lr=0.001, max_examples=0):
    torch.manual_seed(42)
    random.seed(42)
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((data / "vocab.json").read_text())
    sequences = json.loads((data / "train_sequences.json").read_text())
    rows = list(examples(sequences, vocab, max_len))
    random.shuffle(rows)
    if max_examples:
        rows = rows[:max_examples]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GRUPrior(len(vocab), dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        for start in range(0, len(rows), batch_size):
            x, y = batchify(rows[start:start + batch_size], max_len, device)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        print(json.dumps({"epoch": epoch + 1, "loss": loss_sum / len(rows), "examples": len(rows)}), flush=True)
    torch.save({"state_dict": model.cpu().state_dict(), "n_items": len(vocab),
                "dim": dim, "max_len": max_len, "vocab": vocab,
                "training_sequences_sha256": sequence_fingerprint(sequences)}, out / "m1_gru.pt")


class PriorPredictor:
    def __init__(self, checkpoint):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.vocab = ckpt["vocab"]
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.max_len = ckpt["max_len"]
        self.training_sequences_sha256 = ckpt.get("training_sequences_sha256")
        self.model = GRUPrior(ckpt["n_items"], ckpt["dim"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def topk(self, history, k=20, *, include_seen=False):
        ids = [self.vocab[i] for i in history if i in self.vocab][-self.max_len:] or [0]
        x = torch.tensor([ids], dtype=torch.long)
        scores = self.model(x).softmax(-1)[0]
        selected = torch.topk(scores, min(k + len(history), len(self.vocab))).indices.tolist()
        seen = set() if include_seen else set(history)
        return [{"item_id": self.inverse[i], "score": round(scores[i].item(), 8)}
                for i in selected if i in self.inverse and self.inverse[i] not in seen][:k]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-examples", type=int, default=0)
    a = p.parse_args()
    train(a.data, a.out, a.epochs, a.batch_size, max_examples=a.max_examples)
