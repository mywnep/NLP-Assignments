"""Measure throughput and article completion times on one MPS GPU."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from collections import Counter
from itertools import batched, zip_longest
from pathlib import Path

import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from bench_fixed import blend_scores, predict_batch, read_together
from bench_naive import CHECKPOINT, HERE
from check_batch import STRIDE, WINDOW, make_windows
from prepare import LABELS

BATCH_SIZE = 8
METHODS = ("per_article", "round_robin")
CORPUS = HERE / "data/shiji-benji-01-08.json"


def window_batches(texts, tokenizer, method):
    streams = [make_windows(i, text, tokenizer, stride=STRIDE) for i, text in enumerate(texts)]
    if method == "per_article":
        for stream in streams:
            yield from batched(stream, BATCH_SIZE)
    elif method == "round_robin":
        windows = (w for turn in zip_longest(*streams) for w in turn if w is not None)
        yield from batched(windows, BATCH_SIZE)
    else:
        raise ValueError(f"Unknown scheduling method: {method}")


def run_workload(texts, tokenizer, model, method):
    torch.mps.synchronize()
    start = time.perf_counter()
    pending = [[] for _ in texts]
    outputs = [None] * len(texts)
    ready = [0.0] * len(texts)
    batches = []
    for group in window_batches(texts, tokenizer, method):
        logits = predict_batch(group, model, tokenizer)
        batches.append([w.row for w in group])
        for slot, w in enumerate(group):
            row = w.row
            pending[row].append((w, logits[slot:slot + 1, :len(w.ids)]))
            if w.stop == len(texts[row]):
                windows, scores = zip(*pending[row])
                labels = blend_scores(windows, read_together(scores), len(texts[row]))
                restored = "".join(c + LABELS[str(k)] for c, k in zip(texts[row], labels, strict=True))
                outputs[row] = (restored, bytes(labels))
                ready[row] = time.perf_counter() - start
                pending[row].clear()
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    if any(output is None for output in outputs) or any(pending):
        raise RuntimeError("An article did not finish")
    return elapsed, ready, outputs, batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Repeat count must be positive")
    if not torch.backends.mps.is_available():
        parser.error("This benchmark requires PyTorch MPS on macOS")
    docs = json.loads(args.corpus.read_text(encoding="utf8"))["documents"]
    texts = [d["text"] for d in docs]
    if not texts or not all(texts):
        parser.error("The corpus must contain nonempty articles")
    total = sum(map(len, texts))
    tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT, local_files_only=True)
    model = BertForTokenClassification.from_pretrained(CHECKPOINT, local_files_only=True)
    model.to(device="mps", dtype=torch.float16).eval()

    durations = {method: [] for method in METHODS}
    completion = {method: [] for method in METHODS}
    expected_outputs, schedules = {}, {}
    with torch.inference_mode():
        for method in METHODS:
            _, _, expected_outputs[method], schedules[method] = run_workload(texts, tokenizer, model, method)
        for trial in range(args.repeats):
            order = METHODS if trial % 2 == 0 else reversed(METHODS)
            for method in order:
                elapsed, ready, outputs, batches = run_workload(texts, tokenizer, model, method)
                if outputs != expected_outputs[method] or batches != schedules[method]:
                    raise RuntimeError(f"Output or scheduling changed in {method}, round {trial + 1}")
                durations[method].append(elapsed)
                completion[method].append(ready)

    runs = {}
    counts = {}
    for method in METHODS:
        batches = schedules[method]
        counts[method] = Counter(row for group in batches for row in group)
        mean_seconds = statistics.mean(durations[method])
        runs[method] = {
            "batch_volumes": [[docs[i]["volume"] for i in group] for group in batches],
            "forward_calls": len(batches), "mixed_batches": sum(len(set(group)) > 1 for group in batches),
            "seconds_per_workload": durations[method], "mean_seconds": mean_seconds,
            "pooled_characters_per_second": total / mean_seconds, "articles_per_second": len(docs) / mean_seconds,
            "amortized_seconds_per_article": mean_seconds / len(docs),
            "completion_seconds_by_round": completion[method],
            "mean_completion_seconds": statistics.mean(t for trial in completion[method] for t in trial),
        }
    if counts[METHODS[0]] != counts[METHODS[1]]:
        raise RuntimeError("Methods processed different numbers of windows per article")
    articles = []
    for i, doc in enumerate(docs):
        _, baseline = expected_outputs["per_article"][i]
        _, mixed = expected_outputs["round_robin"][i]
        differences = [
            {"position": j, "per_article": a, "round_robin": b}
            for j, (a, b) in enumerate(zip(baseline, mixed, strict=True), 1) if a != b
        ]
        articles.append({
            "volume": doc["volume"], "title": doc["title"], "source": doc["source"],
            "characters": len(texts[i]), "windows": counts["per_article"][i],
            "input_sha256": hashlib.sha256(texts[i].encode()).hexdigest(),
            "label_sha256": {"per_article": hashlib.sha256(baseline).hexdigest(),
                             "round_robin": hashlib.sha256(mixed).hexdigest()},
            "different_labels": differences,
        })
    report = {
        "checkpoint": str(CHECKPOINT.relative_to(HERE)), "device": "mps", "dtype": "float16",
        "torch": torch.__version__, "macos": platform.mac_ver()[0], "window_chars": WINDOW,
        "overlap_chars": WINDOW - STRIDE, "batch_size": BATCH_SIZE, "output_mode": "weighted",
        "characters": total, "articles": articles, "warmup_workloads_per_method": 1,
        "repeats": args.repeats, "timing_order": "Alternate which method goes first on each paired round.",
        "runs": runs,
    }
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for method, run in runs.items():
        print(method, {k: run[k] for k in ("forward_calls", "mean_seconds", "pooled_characters_per_second",
                                          "amortized_seconds_per_article", "mean_completion_seconds")})
    print(f"Different labels: {sum(len(a['different_labels']) for a in articles)} / {total}")


if __name__ == "__main__":
    main()
