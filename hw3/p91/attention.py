"""Compare local and global bidirectional attention on paired evidence retrieval."""

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


LENGTH, WIDTH, HEADS, DEPTH, RADIUS = 64, 32, 4, 4, 4
BATCH, STEPS = 32, 180
DISTANCES = (4, 28, 52)
# 0 = readout, 1 = target event, 2 = other event, 3/4 = the two years.
# Tokens 5–20 represent neutral background. One event and its year occupy two slots.
VOCAB = 21
SCHEDULES = {"local": (), "global_4": (4,), "global_2_4": (2, 4)}


def pairs(count, distance, rng):
    rows = []
    for _ in range(count):
        target = distance + rng.randrange(-1, 2)
        other = rng.choice([i for i in range(2, LENGTH - 1) if abs(i - target) > 2])
        row = [0] + rng.choices(range(5, VOCAB), k=LENGTH - 1)
        row[other:other + 2] = [2, rng.choice((3, 4))]
        row[target - 1] = 1
        for year in (3, 4):
            row[target] = year
            rows.append(row.copy())
    return torch.tensor(rows)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.projection = nn.Linear(WIDTH, WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH)
        self.gate_value = nn.Linear(WIDTH, 4 * WIDTH)
        self.ff_out = nn.Linear(2 * WIDTH, WIDTH)

    def forward(self, x, mask, cos, sin):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).view(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4)

        def rotate(t):
            a, b = t[..., 0::2], t[..., 1::2]
            return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)

        attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=mask)
        x = x + self.projection(attn.transpose(1, 2).reshape(b, n, WIDTH))
        gate, value = self.gate_value(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.ff_out(F.gelu(gate) * value)


class Encoder(nn.Module):
    def __init__(self, global_layers):
        super().__init__()
        self.global_layers = global_layers
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.layers = nn.ModuleList(Block() for _ in range(DEPTH))
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2))
        pos = torch.arange(LENGTH)
        self.register_buffer("local_mask", (pos[:, None] - pos).abs() <= RADIUS)
        head_dim = WIDTH // HEADS
        angle = pos[:, None] * (10000.0 ** (-torch.arange(0, head_dim, 2) / head_dim))
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def forward(self, tokens):
        x = self.embedding(tokens)
        for i, layer in enumerate(self.layers, 1):
            mask = None if i in self.global_layers else self.local_mask
            x = layer(x, mask, self.cos, self.sin)
        return self.output(x[:, 0])


def evaluate(model, tests):
    model.eval()
    scores = {}
    with torch.inference_mode():
        for distance, rows in tests.items():
            preds = torch.cat([model(batch).argmax(-1) for batch in rows.split(BATCH)])
            correct = preds.reshape(-1, 2) == torch.tensor([0, 1])
            scores[distance] = {
                "correct_rows": int(correct.sum()),
                "correct_pairs": int(correct.all(dim=1).sum()),
                "pairs": len(rows) // 2,
            }
    return scores


def run(seed, global_layers, batches, tests):
    torch.manual_seed(seed)
    model = Encoder(global_layers)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    labels = torch.arange(BATCH) % 2
    start = time.perf_counter()
    for rows in batches:
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(rows), labels).backward()
        opt.step()
    train_seconds = time.perf_counter() - start
    scores = evaluate(model, tests)
    sample = tests[DISTANCES[-1]][:BATCH]
    times = []
    with torch.inference_mode():
        for i in range(12):
            start = time.perf_counter()
            model(sample)
            if i >= 2:
                times.append((time.perf_counter() - start) * 1000)
    return dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                train_seconds=train_seconds, median_batch_ms=statistics.median(times), scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    # All schedules and training seeds are evaluated on exactly the same held-out pairs.
    tests = {d: pairs(256, d, random.Random(91000 + d)) for d in DISTANCES}
    report = dict(torch=str(torch.__version__), device="cpu", threads=torch.get_num_threads(),
                  length=LENGTH, depth=DEPTH, width=WIDTH, heads=HEADS, local_radius=RADIUS,
                  batch_size=BATCH, steps=STEPS, runs={name: [] for name in SCHEDULES})
    for seed in (91, 92, 93):
        rng = random.Random(seed)
        batches = [torch.cat([pairs(1, rng.choice(DISTANCES), rng) for _ in range(BATCH // 2)])
                   for _ in range(STEPS)]
        for name, layers in SCHEDULES.items():
            result = run(seed, layers, batches, tests)
            report["runs"][name].append(result)
            print(seed, name, [s["correct_pairs"] for s in result["scores"].values()], flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
