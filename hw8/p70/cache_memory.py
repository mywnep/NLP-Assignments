"""Qwen prefix reuse, decoding cost and controlled many-key recall."""

import copy
import json
import random
import re
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


def kv_arrays(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def timing(model, tok):
    filler = tok.encode(" This manual records the status of each parcel.", add_special_tokens=False)
    runs = []
    for length in [128, 1024, 4096, 12288]:
        ids = torch.tensor([(filler * (length // len(filler)+1))[:length]], device="cuda")
        follow = torch.tensor([[filler[-1]]], device="cuda")
        cold, _ = timed(lambda: model(ids, use_cache=True, logits_to_keep=1))
        pairs = kv_arrays(cold.past_key_values)
        nbytes = sum(t.numel()*t.element_size() for pair in pairs for t in pair)
        # Host cache contains exactly the K/V tensors, no model weights or disk/network traffic.
        host = [(k.cpu(), v.cpu()) for k, v in pairs]
        from transformers import DynamicCache
        def restore():
            cache = DynamicCache()
            for i,(k,v) in enumerate(host):
                cache.update(k.to("cuda"), v.to("cuda"), i)
            return cache
        observations = []
        for rep in range(7):
            def recompute():
                return model(torch.cat((ids, follow), dim=1), use_cache=True, logits_to_keep=1)
            def load_and_append():
                return model(follow, past_key_values=restore(), use_cache=True, logits_to_keep=1)
            if rep % 2:
                hot, t_hot = timed(load_and_append)
                full, t_full = timed(recompute)
            else:
                full, t_full = timed(recompute)
                hot, t_hot = timed(load_and_append)
            equal_id = hot.logits[0,-1].argmax().item() == full.logits[0,-1].argmax().item()
            resident = copy.deepcopy(cold.past_key_values)
            _, t_step = timed(lambda: model(follow,past_key_values=resident,use_cache=True,logits_to_keep=1))
            observations.append({"full_ms":t_full, "host_reload_and_append_ms":t_hot,
                                 "resident_one_token_ms":t_step, "same_top_id":equal_id})
            del full, hot, resident
        runs.append({"prefix_tokens":length, "cache_bytes":nbytes, "trials":observations,
            "median_ms":{k:statistics.median(r[k] for r in observations) for k in
                         ["full_ms","host_reload_and_append_ms","resident_one_token_ms"]}})
    manual = tok.encode("Technical manual: a damaged parcel must be inspected before payment.")
    questions = [tok.encode(s) for s in ["Refund the parcel?", "Who pays for shipping?"]]
    def cached(ids):
        return kv_arrays(model(torch.tensor([ids],device="cuda"),use_cache=True,logits_to_keep=1).past_key_values)
    probe = {}
    for layout in ["manual_first","question_first"]:
        variants = [manual+q if layout=="manual_first" else q+manual for q in questions]
        layers = [cached(v) for v in variants]
        diffs = []
        for layer in range(len(layers[0])):
            states = []
            for j in range(2):
                offset = 0 if layout == "manual_first" else len(questions[j])
                states.append(layers[j][layer][0][:,:,offset:offset+len(manual)].float())
            diffs.append((states[0]-states[1]).abs().max().item())
        shared = next((i for i,(a,b) in enumerate(zip(*variants)) if a != b),min(map(len,variants)))
        probe[layout] = {"shared_token_prefix":shared,"manual_length":len(manual),
                         "question_lengths":list(map(len,questions)), "max_key_diff_by_layer":diffs}
    return {"lengths":runs,"order":probe,"host_cache":"pageable host RAM, no network or disk"}


def recall(model, tok):
    rows = []
    filler = tok.encode(" Old shipment records remain in the archive.",add_special_tokens=False)
    system = "Read the register. Answer with the six-digit code only."
    def encode(text):
        return tok.encode(text,add_special_tokens=False)
    prefix = encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nRegister:\n")
    for budget in [4096, 16384]:
        for similar in [False, True]:
            for seed, goal in enumerate([10,33,66,89], start=441):
                rng = random.Random(seed)
                keys = [f"AX-{i:04d}" for i in range(100)] if similar else [
                    "".join(rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ",6)) for _ in range(100)]
                rng.shuffle(keys)
                nums = random.Random(seed+900).sample(range(100000,1000000),100)
                end = encode(f"\nWhat is the code for {keys[goal]}? Digits only.<|im_end|>\n<|im_start|>assistant\n")
                body = budget-len(prefix)-len(end)
                offsets = [i*body//100 for i in range(101)]
                for count in [1,100]:
                    doc = []
                    for i in range(100):
                        allocation = offsets[i+1]-offsets[i]
                        line = encode(f"\n{keys[i]} = {nums[i]}\n") if (count==100 or i==goal) else []
                        assert len(line)<=allocation
                        doc.extend(line + (filler*(allocation//len(filler)+1))[:allocation-len(line)])
                    data = torch.tensor([prefix+doc+end],device="cuda")
                    assert data.shape[1] == budget
                    generated = model.generate(data,attention_mask=torch.ones_like(data),
                        do_sample=False,max_new_tokens=12,pad_token_id=tok.eos_token_id)
                    reply = tok.decode(generated[0,budget:],skip_special_tokens=True).strip()
                    first = re.search(r"(?<!\d)\d{6}(?!\d)",reply)
                    available = nums if count==100 else [nums[goal]]
                    category = ("exact" if reply==str(nums[goal]) else "correct_with_extra" if first and first[0]==str(nums[goal])
                                else "another_record" if first and int(first[0]) in available
                                else "other_number" if first else "no_six_digit_code")
                    rows.append({"tokens":budget,"seed":seed,"similar_keys":similar,"records":count,
                        "query_offset":len(prefix)+offsets[goal],"key":keys[goal],"gold":nums[goal],
                        "reply":reply,"outcome":category})
    return rows


@torch.inference_mode()
def main():
    path=Path("models/Qwen2.5-0.5B-Instruct")
    tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    torch.manual_seed(7)
    cache=timing(model,tok)
    revision=(path/"source_revision").read_text().strip()
    Path("cache.json").write_text(json.dumps({"model":path.name,"revision":revision,**cache},indent=2)+"\n")
    results=recall(model,tok)
    Path("recall.json").write_text(json.dumps({"model":path.name,"revision":revision,
        "max_generated":12,"decoding":"greedy","rows":results},indent=2)+"\n")


if __name__=="__main__":
    main()
