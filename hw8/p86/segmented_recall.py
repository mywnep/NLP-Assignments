"""Six-digit register recall with a trained segment memory and a fixed slot grammar."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEGMENT = 128  # Eight input symbols in each slot, up to 1,024 symbols per segment.
KEY_DIM, DIGIT_DIM = 64, 12
KEYS, STEPS = 256, 450
TRAIN_SEED = 6187


class RegisterMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Embedding(KEYS + 1, KEY_DIM)
        self.digits = nn.Embedding(10, DIGIT_DIM)
        self.decoder = nn.Linear(DIGIT_DIM, 10)
        self.mix = nn.Parameter(torch.tensor(0.0))

    def forward(self, slots, query):
        # [key, six digit tokens, delimiter]. Key 0 is an explicitly empty slot.
        batch = slots.shape[0]
        matrix = self.key.weight.new_zeros(batch, KEY_DIM, 6 * DIGIT_DIM)
        norm = self.key.weight.new_zeros(batch, KEY_DIM, 1)
        q_raw = self.key(query)[:, None, :]
        q = F.elu(q_raw) + 1
        for segment in slots.split(SEGMENT, dim=1):
            key_ids = segment[:, :, 0].long()
            live = key_ids.ne(0)
            raw = self.key(key_ids)
            k = (F.elu(raw) + 1) * live.unsqueeze(-1)
            v = self.digits(segment[:, :, 1:7].long()).flatten(2)
            old = (k @ matrix) / (k @ norm).clamp_min(1e-6)
            matrix = matrix + k.transpose(1, 2) @ (v - old)
            norm = norm + k.sum(1).unsqueeze(-1)
        # The query is a new event following the stream. Its local window is the last segment.
        memory = (q @ matrix) / (q @ norm).clamp_min(1e-6)
        scores = (q_raw @ raw.transpose(1, 2)) / KEY_DIM**0.5
        weights = scores.masked_fill(~live[:, None], -10000).softmax(2) * live[:, None]
        local = weights @ v
        out = self.mix.sigmoid() * memory + (1-self.mix.sigmoid()) * local
        return self.decoder(out.reshape(batch, 6, DIGIT_DIM))


def training_batch(rng):
    batch, length = 32, 4*SEGMENT
    slots = np.zeros((batch,length,8), dtype=np.int16)
    slots[:,:,1:7] = rng.integers(0,10,(batch,length,6),dtype=np.int16)
    slots[:,:,7] = 257
    queries, labels = [], []
    for row in slots:
        count = int(rng.choice([1,2,4,8,16]))
        pos = rng.choice(length,count,replace=False)
        keys = rng.choice(np.arange(1,KEYS+1),count,replace=False)
        row[pos,0] = keys
        selected = rng.integers(count)
        queries.append(keys[selected])
        labels.append(row[pos[selected],1:7])
    return (torch.from_numpy(slots).cuda(), torch.tensor(queries,device="cuda"),
            torch.from_numpy(np.stack(labels)).long().cuda())


def test_pair(seed, length):
    # Both inputs have exactly the same filler, digits, query key and target position.
    rng = np.random.default_rng(seed)
    l = length//8
    full = np.zeros((l,8), dtype=np.int16)
    full[:,1:7] = rng.integers(0,10,(l,6),dtype=np.int16)
    full[:,7] = 257
    positions = rng.choice(l,100,replace=False)
    keys = rng.choice(np.arange(1,KEYS+1),100,replace=False)
    numbers = rng.choice(900_000,100,replace=False)+100_000
    full[positions,1:7] = [[int(d) for d in str(n)] for n in numbers]
    target = rng.integers(100)
    full[positions,0] = keys
    single = full.copy()
    single[:,0] = 0
    single[positions[target],0] = keys[target]
    assert np.count_nonzero(single!=full)==99
    return single, full, int(keys[target]), int(8*positions[target]), int(numbers[target])


@torch.inference_mode()
def evaluate(model, length):
    records = []
    for seed in range(9001,9025,4):
        pairs = [test_pair(s,length) for s in range(seed,seed+4)]
        for arm, count in [(0,1),(1,100)]:
            data = np.stack([r[arm] for r in pairs])
            q = torch.tensor([r[2] for r in pairs],device="cuda")
            guess = model(torch.from_numpy(data).cuda(),q).argmax(-1).tolist()
            for i, sample in enumerate(data):
                key, offset, gold = pairs[i][2:]
                coded = lambda digits: "".join(str(int(d)) for d in digits)
                written = sample[sample[:,0]!=0]
                lookup = {int(r[0]):coded(r[1:7]) for r in written}
                assert len(lookup)==count and lookup[key]==str(gold)
                reply = coded(guess[i])
                records.append({"seed":seed+i,"input_symbols":length,"input_sha256":hashlib.sha256(sample.tobytes()).hexdigest(),
                                "records":count,"query_key":key,"offset":offset,"gold":str(gold),"answer":reply,
                                "exact":reply==str(gold),"another_record":reply in set(lookup.values()) and reply!=str(gold),
                                "index_answer":lookup[key]})
    return records


def main():
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    model = RegisterMemory().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.012)
    for _ in range(STEPS):
        x,q,y = training_batch(rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x,q).flatten(0,1),y.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    assert torch.isfinite(loss)
    model.eval()
    runs = evaluate(model,4096) + evaluate(model,1_000_000)
    result = {"source":"https://arxiv.org/abs/2404.07143","task":"structured register with a supplied slot grammar",
              "training_seed":TRAIN_SEED,"steps":STEPS,"batch":32,"train_symbols_per_example":4096,
              "segment_slots":SEGMENT,"key_dimension":KEY_DIM,"digit_dimension":DIGIT_DIM,
              "persistent_state_bytes":KEY_DIM*(6*DIGIT_DIM+1)*4,
              "learned_memory_mix":model.mix.sigmoid().item(),"last_train_loss":loss.item(),"runs":runs}
    Path("segmented.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
