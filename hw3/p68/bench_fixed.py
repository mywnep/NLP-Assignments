"""Compare serial and batched decoding of the same unpunctuated article on MPS."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from bench_naive import CHECKPOINT, CLASSICAL_REFERENCE, HERE, decode, quality, read_reference
from check_batch import STRIDE, WINDOW, make_windows, select_windows
from prepare import LABELS


class Setting(NamedTuple):
    batch_size: int
    dtype: str
    overlap: int | None  # The adaptive baseline chooses the next start from the predictions.
    output_mode: str = "per-batch"


def predict_batch(group, model, tokenizer):
    batch = tokenizer.pad([{"input_ids": w.ids} for w in group], return_tensors="pt",
                          return_attention_mask=True, verbose=False).to(model.device)
    return model(**batch).logits


def batch_logits(windows, model, tokenizer, batch_size):
    for first in range(0, len(windows), batch_size):
        yield predict_batch(windows[first:first + batch_size], model, tokenizer)


def read_together(batches):
    """Transfer all model outputs to the CPU once, preserving each padded batch shape."""
    batches = list(batches)
    if not batches:
        return []
    flat = torch.cat([batch.reshape(-1) for batch in batches]).cpu()
    parts = flat.split([batch.numel() for batch in batches])
    return [part.view(batch.shape) for part, batch in zip(parts, batches, strict=True)]


def blend_scores(windows, cpu_batches, text_length):
    """Sum class logits with triangular weights; dividing by the weight sum leaves argmax unchanged."""
    scores = np.zeros((text_length, len(LABELS)), dtype=np.float32)
    rows = (row for batch in cpu_batches for row in batch.numpy())
    for w, logits in zip(windows, rows, strict=True):
        first_tokens = [j for j, pos in enumerate(w.positions) if pos is not None]
        distance = np.arange(1, w.stop - w.start + 1, dtype=np.float32)
        weights = np.minimum(distance, distance[::-1])
        scores[w.start:w.stop] += logits[first_tokens].astype(np.float32) * weights[:, None]
    return scores.argmax(axis=1).tolist()


def decode_fixed(text, model, tokenizer, batch_size, *, stride=STRIDE, output_mode="per-batch"):
    windows = list(make_windows(0, text, tokenizer, stride=stride))
    logits = batch_logits(windows, model, tokenizer, batch_size)
    if output_mode == "weighted":
        predictions = blend_scores(windows, read_together(logits), len(text))
        trace = [{"start": w.start, "stop": w.stop} for w in windows]
    else:
        owners = select_windows([{"text": text}], windows)[0]
        batches = (scores.argmax(-1) for scores in logits)
        if output_mode == "once":
            batches = read_together(batches)
        elif output_mode != "per-batch":
            raise ValueError(f"Unknown output mode: {output_mode}")
        rows = (row for batch in batches for row in batch.tolist())
        predictions, trace = [], []
        for i, (w, labels) in enumerate(zip(windows, rows, strict=True)):
            kept_from = len(predictions)
            for token, pos in enumerate(w.positions):
                if pos is not None and owners[pos] == i:
                    assert pos == len(predictions)
                    predictions.append(labels[token])
            trace.append({"start": w.start, "stop": w.stop, "kept_from": kept_from,
                          "kept_until": len(predictions)})
    restored = "".join(c + LABELS[str(k)] for c, k in zip(text, predictions, strict=True))
    return restored, predictions, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=CLASSICAL_REFERENCE)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--overlap", nargs="+", type=int, default=[WINDOW - STRIDE],
                        help="Overlap in characters for fixed windows (default: 100)")
    parser.add_argument("--dtype", nargs="+", choices=["float32", "float16"], default=["float32"],
                        help="Precision for fixed windows; the adaptive reference always uses float32")
    parser.add_argument("--output-mode", nargs="+", choices=["per-batch", "once", "weighted"],
                        default=["per-batch"], help="Read labels per batch, read together, or blend window logits")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or args.repeats < 1:
        parser.error("Batch sizes and repeat count must be positive")
    if any(not 0 <= overlap < WINDOW for overlap in args.overlap):
        parser.error(f"Overlap must be between 0 and {WINDOW - 1} characters")
    if not torch.backends.mps.is_available():
        parser.error("This benchmark requires PyTorch MPS on macOS")

    record, text, gold = read_reference(args.reference)
    tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT, local_files_only=True)
    fixed_settings = dict.fromkeys(product(args.batch_sizes, args.dtype, args.overlap, args.output_mode))
    settings = [Setting(1, "float32", None, "per-batch"), *(Setting(*values) for values in fixed_settings)]
    models = {}
    for dtype in dict.fromkeys(s.dtype for s in settings):
        model = BertForTokenClassification.from_pretrained(CHECKPOINT, local_files_only=True)
        models[dtype] = model.to(device="mps", dtype=getattr(torch, dtype)).eval()

    def run(setting):
        model = models[setting.dtype]
        if setting.overlap is None:
            return decode(text, model, tokenizer)
        return decode_fixed(text, model, tokenizer, setting.batch_size,
                            stride=WINDOW - setting.overlap, output_mode=setting.output_mode)

    times = {s: [] for s in settings}
    with torch.inference_mode():
        warm = {s: run(s) for s in settings}
        for trial in range(args.repeats):
            offset = trial % len(settings)
            for setting in settings[offset:] + settings[:offset]:
                torch.mps.synchronize()
                start = time.perf_counter()
                result = run(setting)
                torch.mps.synchronize()
                times[setting].append(time.perf_counter() - start)
                if result != warm[setting]:
                    raise RuntimeError(f"Predictions or window positions changed on repeat {trial + 1}, {setting=}")

    runs = []
    for setting in settings:
        _, predictions, windows = warm[setting]
        batch_size = setting.batch_size
        elapsed = statistics.median(times[setting])
        runs.append({
            "method": "adaptive" if setting.overlap is None else "fixed",
            "dtype": setting.dtype, "fixed_overlap_chars": setting.overlap, "output_mode": setting.output_mode,
            "batch_size": batch_size, "windows": len(windows),
            "forward_calls": (len(windows) + batch_size - 1) // batch_size,
            "total_characters_read": sum(w["stop"] - w["start"] for w in windows),
            "seconds_per_article": times[setting], "median_seconds": elapsed,
            "characters_per_second": len(text) / elapsed, "quality": quality(gold, predictions),
            "predicted_labels": "".join(map(str, predictions)), "windows_zero_based_half_open": windows,
        })
    report = {
        "article": record["article"], "source": record["source"], "characters": len(text),
        "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "gold_labels_sha256": hashlib.sha256(bytes(gold)).hexdigest(),
        "checkpoint": str(CHECKPOINT.relative_to(HERE)), "device": "mps",
        "torch": torch.__version__, "macos": platform.mac_ver()[0],
        "window_chars": WINDOW, "warmup_passes_per_method": 1,
        "timing_order": "Rotate the first method by one position each round.", "runs": runs,
    }
    if len(models) == 1:
        report["dtype"] = next(iter(models))
    if len(set(args.overlap)) == 1:
        report["fixed_stride_chars"] = WINDOW - args.overlap[0]
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for run_result in runs:
        print({k: v for k, v in run_result.items() if k not in {"predicted_labels", "windows_zero_based_half_open"}})


if __name__ == "__main__":
    main()
