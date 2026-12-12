"""Small, matched capacity and active matrix-multiply experiment for L5 P54–62."""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


D, EXPERTS, LENGTH, BATCH, STEPS = 32, 8, 12, 64, 600
ROWS = 2 * D * (EXPERTS - 1)
PATTERNS = torch.randperm(64, generator=torch.Generator().manual_seed(31415)) % 8


def examples(generator, batch):
    # Distinct filler, a recurrent suffix, and a distant bit. Targets have eight classes.
    x = torch.randint(20, 48, (batch, LENGTH), generator=generator)
    bit, context_task = torch.randint(2, (2, batch), generator=generator)
    pattern = torch.randint(64, (batch,), generator=generator)
    x[:, 0], x[:, 1] = bit, 2 + context_task
    x[:, -2], x[:, -1] = 4 + pattern // 8, 12 + pattern % 8
    y = (PATTERNS[pattern] + context_task * bit * 4) % 8
    return x.cuda(), y.cuda(), context_task.cuda()


class Model(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.words, self.pos = nn.Embedding(48, D), nn.Embedding(LENGTH, D)
        self.attn = nn.MultiheadAttention(D, 4, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, D * 2), nn.GELU(), nn.Linear(D * 2, D))
        self.out = nn.Linear(D, 8)
        if arm == "table":
            self.table = nn.Embedding(ROWS, D)
            self.key = nn.Linear(D, D, bias=False)
            self.value = nn.Linear(D, D, bias=False)
            self.context = nn.Linear(D, EXPERTS, bias=False)
        if arm == "moe":
            self.router = nn.Linear(D, EXPERTS, bias=False)
            self.up = nn.Parameter(torch.randn(EXPERTS, D, D) / math.sqrt(D))
            self.down = nn.Parameter(torch.randn(EXPERTS, D, D) / math.sqrt(D))

    def table_read(self, x, h, shift=0):
        previous = F.pad(x[:, :-1], (1, 0), value=0)
        address = ((previous * 48 + x) % ROWS + shift) % ROWS
        row = self.table(address)
        gate = torch.sigmoid(self.context(h) +
            (F.normalize(self.key(row), dim=-1) * F.normalize(h, dim=-1)).sum(-1, keepdim=True))
        value = self.value(row)
        addition = (gate.unsqueeze(-1) * value.unflatten(-1, (EXPERTS, D // EXPERTS))).flatten(-2)
        return address, row, gate, addition

    def hidden(self, x):
        h = self.words(x) + self.pos(torch.arange(LENGTH, device=x.device))
        mask = torch.ones(LENGTH, LENGTH, device=x.device, dtype=torch.bool).triu(1)
        return self.norm1(h + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0])

    def forward(self, x, ablate=None):
        h = self.hidden(x)
        if self.arm == "table" and ablate != "off":
            h = h + self.table_read(x, h, 1 if ablate == "shift" else 0)[-1]
        if self.arm == "moe":
            flat = h.flatten(0, 1)
            prob, idx = self.router(flat).softmax(-1).max(-1)
            mid = F.gelu(torch.bmm(flat[:, None], self.up[idx]))
            scaled = prob[:, None] * torch.bmm(mid, self.down[idx]).squeeze(1)
            h = h + scaled.reshape_as(h)
        return self.out(self.norm2(h + self.ff(h))[:, -1])


@torch.inference_mode()
def evaluate(model, batches, ablate=None):
    correct = [0, 0]
    totals = [0, 0]
    loss = 0.0
    for x, y, task in batches:
        logits = model(x, ablate)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        for group in (0, 1):
            select = task == group
            correct[group] += ((logits.argmax(-1) == y) & select).sum().item()
            totals[group] += select.sum().item()
    return {"local_hits": correct[0], "local_n": totals[0], "context_hits": correct[1],
            "context_n": totals[1], "loss": loss / sum(totals)}


def main():
    torch.set_num_threads(1)
    test_rng = torch.Generator().manual_seed(40004)
    batches = [examples(test_rng, 128) for _ in range(16)]
    runs = []
    for seed in [13, 29, 47]:
        for arm in ["base", "table", "moe"]:
            torch.manual_seed(seed)
            model = Model(arm).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            train_rng = torch.Generator().manual_seed(8200 + seed)
            torch.cuda.synchronize()
            start = time.monotonic()
            for _ in range(STEPS):
                x, y, _ = examples(train_rng, BATCH)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x), y).backward()
                opt.step()
            torch.cuda.synchronize()
            model.eval()
            row = {"seed": seed, "arm": arm, "train_seconds": time.monotonic() - start,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "test": evaluate(model, batches)}
            if arm == "table":
                row["off"] = evaluate(model, batches, "off")
                row["shift_one_row"] = evaluate(model, batches, "shift")
                with torch.inference_mode():
                    x = batches[0][0][:1].repeat(2, 1)
                    x[:, 0] = torch.tensor([0, 1], device=x.device)
                    h = model.hidden(x)
                    addr, vector, gate, contribution = model.table_read(x, h)
                    assert addr[0, -1] == addr[1, -1] and torch.equal(vector[0, -1], vector[1, -1])
                    same_ids = x[:1].expand_as(x)
                    swapped_h = h[:1].expand_as(h).clone()
                    swapped_h[1,-1] = h[1,-1]
                    fixed_addr, fixed_vector, fixed_gate, _ = model.table_read(same_ids, swapped_h)
                    assert torch.equal(fixed_vector[0,-1], fixed_vector[1,-1])
                    torch.testing.assert_close(fixed_gate[:,-1], gate[:,-1])
                    row["gate_probe"] = {"inputs": x.tolist(), "addr": addr[:, -1].tolist(),
                        "row_max_diff": (vector[0,-1] - vector[1,-1]).abs().max().item(),
                        "hidden_max_diff": (h[0,-1] - h[1,-1]).abs().max().item(),
                        "gates": gate[:, -1].tolist(), "fixed_token_ids": same_ids[0].tolist(),
                        "fixed_id_addresses": fixed_addr[:, -1].tolist(),
                        "fixed_id_swapped_state_gates": fixed_gate[:, -1].tolist(),
                        "added_vector_l2": contribution[:, -1].norm(dim=-1).tolist()}
            runs.append(row)
            print(seed, arm, row["test"], flush=True)
    assert len({r["parameters"] for r in runs if r["arm"] != "base"}) == 1
    output = {"task": "synthetic recurring bigrams and a distant contextual bit",
              "seeds": [13,29,47], "steps": STEPS, "batch": BATCH, "tokens_per_run": STEPS*BATCH*LENGTH,
              "test_items": 2048, "extra_forward_matrix_macs_per_token": 2*D*D + D*EXPERTS,
              "cost_scope": "active learned matrix products; lookup, top-1, activations and memory differ",
              "table_rows": ROWS, "experts": EXPERTS, "runs": runs}
    Path("lookup_moe.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
