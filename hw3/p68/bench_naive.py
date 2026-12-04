"""Time batch-one, sentence-dependent sliding-window inference on one article."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from alignment import character_pieces
from check_batch import micro_f1
from prepare import DIGITS, LABELS, encode, normalize

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "models/bert-base-tokens4096-rare2/checkpoint-7995"
CLASSICAL_REFERENCE = HERE / "data/shiji-xiangyu-benji.json"
WINDOW = 400
PREFIX = 300
FULL_STOP = int(DIGITS["。"])
SENTENCE_ENDS = {int(DIGITS[c]) for c in "。？！"}


def read_article(article):
    with (HERE / "data/test.jsonl").open(encoding="utf8") as stream:
        rows = [row for line in stream if (row := json.loads(line))["article"] == article]
    if not rows:
        raise ValueError(f"Article {article} not found in test.jsonl")
    rows.sort(key=lambda row: row["line"])
    text = "".join(row["text"] for row in rows)
    gold = [int(k) for row in rows for k in row["labels"]]
    assert len(gold) == len(text)
    return text, gold, len(rows)


def read_reference(path):
    record = json.loads(path.read_text(encoding="utf8"))
    target = "".join(normalize(paragraph) for paragraph in record["paragraphs"])
    pair = encode(target)
    if not target or pair is None:
        raise ValueError(f"Cannot align the reference punctuation in {path}")
    text, labels = pair
    return record, text, [int(label) for label in labels]


def predict_window(text, model, tokenizer):
    ids = [tokenizer.cls_token_id]
    first_tokens = []
    for pieces in character_pieces(text, tokenizer):
        if len(ids) + len(pieces) + 1 > model.config.max_position_embeddings:
            break
        first_tokens.append(len(ids))
        ids.extend(pieces)
    if not first_tokens:
        raise ValueError("No character fits in the model input")
    ids.append(tokenizer.sep_token_id)
    x = torch.tensor([ids], device=model.device)
    logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits
    labels = logits[0].argmax(-1).tolist()
    return [labels[i] for i in first_tokens]


def decode(text, model, tokenizer):
    labels, trace = [], []
    while len(labels) < len(text):
        start = len(labels)
        predictions = predict_window(text[start:start + WINDOW], model, tokenizer)
        stop = start + len(predictions)
        if stop == len(text):
            keep, reason = len(predictions), "end_of_text"
        else:
            prefix = predictions[:PREFIX]
            cut = next((i + 1 for i in reversed(range(len(prefix))) if prefix[i] == FULL_STOP), None)
            keep, reason = (cut, "full_stop") if cut is not None else (len(prefix), "fallback")
        labels.extend(predictions[:keep])
        trace.append({"start": start, "stop": stop, "kept_until": start + keep, "reason": reason})
    restored = "".join(c + LABELS[str(k)] for c, k in zip(text, labels, strict=True))
    return restored, labels, trace


def quality(gold, pred):
    boundaries = [label in SENTENCE_ENDS for label in gold]
    predicted_boundaries = [label in SENTENCE_ENDS for label in pred]
    return {"punct_micro_f1": micro_f1(gold, pred)[-1],
            "boundary_f1": micro_f1(boundaries, predicted_boundaries)[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--reference", type=Path, default=CLASSICAL_REFERENCE,
                        help="Punctuated reference JSON (default: Shiji, Annals of Xiang Yu)")
    inputs.add_argument("--article", help="Use a newspaper article ID from data/test.jsonl")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not torch.backends.mps.is_available():
        parser.error("This benchmark requires PyTorch MPS on macOS")
    if args.article is None:
        record, text, gold = read_reference(args.reference)
        article, paragraphs, source = record["article"], len(record["paragraphs"]), record["source"]
    else:
        article, source = args.article, "data/test.jsonl"
        text, gold, paragraphs = read_article(article)
    tokenizer = BertTokenizerFast.from_pretrained(CHECKPOINT, local_files_only=True)
    model = BertForTokenClassification.from_pretrained(CHECKPOINT, local_files_only=True).float().to("mps").eval()

    timings = []
    with torch.inference_mode():
        reference = decode(text, model, tokenizer)  # Warm up all window shapes in this article.
        for _ in range(args.repeats):
            torch.mps.synchronize()
            start_time = time.perf_counter()
            output = decode(text, model, tokenizer)
            torch.mps.synchronize()
            timings.append(time.perf_counter() - start_time)
            assert output == reference
    _, predictions, trace = reference
    assert len(predictions) == len(text) == sum(w["kept_until"] - w["start"] for w in trace)
    seams = [w["kept_until"] for w in trace[:-1]]
    near = sorted({i for cut in seams for i in range(max(0, cut - 10), min(len(text), cut + 10))})
    median = statistics.median(timings)
    report = {
        "article": article, "source": source, "paragraphs": paragraphs, "characters": len(text),
        "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "gold_labels_sha256": hashlib.sha256(bytes(gold)).hexdigest(),
        "checkpoint": str(CHECKPOINT.relative_to(HERE)), "torch": torch.__version__,
        "device": "mps", "dtype": "float32", "macos": platform.mac_ver()[0],
        "window_chars": WINDOW, "prefix_chars": PREFIX, "batch_size": 1, "warmup_passes": 1,
        "seconds_per_article": timings, "median_seconds": median,
        "characters_per_second": len(text) / median,
        "total_characters_read": sum(w["stop"] - w["start"] for w in trace),
        "fallbacks": sum(w["reason"] == "fallback" for w in trace),
        "quality": quality(gold, predictions), "seam_characters": len(near),
        "seam_quality": quality([gold[i] for i in near], [predictions[i] for i in near]),
        "predicted_labels": "".join(map(str, predictions)),
        "windows_zero_based_half_open": trace,
    }
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in {"windows_zero_based_half_open", "predicted_labels"}}, ensure_ascii=False))
    print(f"{len(trace)} windows. First three: {trace[:3]}")


if __name__ == "__main__":
    main()
