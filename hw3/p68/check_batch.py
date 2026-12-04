"""CPU-only P68 pipeline check. Pass the local bert-base-chinese tokenizer directory."""
import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

from alignment import character_pieces
from prepare import LABELS

IGNORE = -100
WINDOW = 400
STRIDE = 300


@dataclass
class Window:
    row: int
    start: int
    stop: int
    ids: list
    positions: list  # Original character index on its first subtoken, None elsewhere.


def sample_rows(path):
    short, long_rows = [], []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            size = len(record["text"])
            if size <= WINDOW and len(short) < 24:
                short.append(record)
            elif size > 512 and len(long_rows) < 2:
                long_rows.append(record)
            elif size > 1000 and len(long_rows) == 2:
                long_rows.append(record)
            if len(short) == 24 and len(long_rows) == 3:
                break
    assert len(short) == 24 and len(long_rows) == 3
    return short + long_rows


def make_windows(row, text, tokenizer, *, stride=STRIDE):
    if not 1 <= stride <= WINDOW:
        raise ValueError(f"stride must be between 1 and {WINDOW}")
    pieces = character_pieces(text, tokenizer)

    start = 0
    while start < len(text):
        ids, positions = [tokenizer.cls_token_id], [None]
        stop = start
        for pos in range(start, min(start + WINDOW, len(text))):
            group = pieces[pos]
            if len(ids) + len(group) + 1 > 512:
                break
            ids.extend(group)
            positions.extend([pos] + [None] * (len(group) - 1))
            stop = pos + 1
        assert stop > start
        ids.append(tokenizer.sep_token_id)
        positions.append(None)
        yield Window(row, start, stop, ids, positions)
        if stop == len(text):
            break
        start = min(start + stride, stop)


def select_windows(rows, windows):
    # Prefer the window with more context on the nearer edge; ties go to the earlier one.
    owners = [[-1] * len(r["text"]) for r in rows]
    margins = [[-1] * len(r["text"]) for r in rows]
    for index, w in enumerate(windows):
        for pos in range(w.start, w.stop):
            margin = min(pos - w.start, w.stop - 1 - pos)
            if margin > margins[w.row][pos]:
                owners[w.row][pos] = index
                margins[w.row][pos] = margin
    assert all(owner >= 0 for row in owners for owner in row)
    return owners


def micro_f1(gold, pred):
    tp = fp = fn = 0
    for g, p in zip(gold, pred, strict=True):
        tp += (p == g and g != 0)
        fp += (p != g and p != 0)
        fn += (p != g and g != 0)
    denom = 2 * tp + fp + fn
    return tp, fp, fn, 2 * tp / denom if denom else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_dir")
    args = parser.parse_args()
    torch.manual_seed(68)
    torch.set_num_threads(2)
    tokenizer = BertTokenizerFast.from_pretrained(args.tokenizer_dir, local_files_only=True)
    rows = sample_rows(Path(__file__).parent / "data/train.jsonl")
    windows = [w for i, row in enumerate(rows) for w in make_windows(i, row["text"], tokenizer)]
    owners = select_windows(rows, windows)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=64, num_hidden_layers=2,
                        num_attention_heads=4, intermediate_size=128, num_labels=8,
                        pad_token_id=tokenizer.pad_token_id)
    model = BertForTokenClassification(config).cpu().eval()
    totals = Counter()
    gold_rows = [[None] * len(row["text"]) for row in rows]
    pred_rows = [[None] * len(row["text"]) for row in rows]
    loss_sum = 0.0
    with torch.inference_mode():
        for first in range(0, len(windows), 4):
            group = windows[first:first + 4]
            batch = tokenizer.pad([{"input_ids": w.ids} for w in group], return_tensors="pt")
            labels = torch.full_like(batch.input_ids, IGNORE)
            for i, w in enumerate(group):
                assert w.ids[0] == tokenizer.cls_token_id and w.ids[-1] == tokenizer.sep_token_id
                assert batch.attention_mask[i].sum().item() == len(w.ids) <= 512
                assert [p for p in w.positions if p is not None] == list(range(w.start, w.stop))
                for j, pos in enumerate(w.positions):
                    if pos is not None and owners[w.row][pos] == first + i:
                        labels[i, j] = int(rows[w.row]["labels"][pos])
            result = model(**batch, labels=labels)
            active = labels != IGNORE
            assert torch.isfinite(result.loss)
            # Active-only CE must match the model's default unweighted cross entropy.
            torch.testing.assert_close(result.loss, F.cross_entropy(result.logits[active], labels[active]))
            assert (labels[batch.attention_mask == 0] == IGNORE).all()
            predicted = result.logits.argmax(-1)
            for i, w in enumerate(group):
                assert labels[i, 0] == labels[i, len(w.ids) - 1] == IGNORE
                for j in active[i].nonzero().flatten().tolist():
                    pos = w.positions[j]
                    assert gold_rows[w.row][pos] is None
                    gold_rows[w.row][pos] = labels[i, j].item()
                    pred_rows[w.row][pos] = predicted[i, j].item()
            totals["padding"] += (batch.attention_mask == 0).sum().item()
            totals["active"] += active.sum().item()
            loss_sum += result.loss.item() * active.sum().item()

    gold = []
    pred = []
    for row, restored, guesses in zip(rows, gold_rows, pred_rows, strict=True):
        assert restored == list(map(int, row["labels"])) and None not in guesses
        assert "".join(c + LABELS[str(y)] for c, y in zip(row["text"], restored, strict=True)) == row["target"]
        gold.extend(restored)
        pred.extend(guesses)
    assert totals["padding"] > 0 and totals["active"] == len(gold)
    positives = sum(g != 0 for g in gold)
    perfect = micro_f1(gold, gold)
    zeros = micro_f1(gold, [0] * len(gold))
    assert perfect == (positives, 0, 0, 1.0) and zeros == (0, 0, positives, 0.0)
    # One correct mark, one wrong type, two spurious marks, one omitted mark.
    mixed = micro_f1([1, 2, 0, 3, 0], [1, 1, 2, 0, 4])
    assert mixed == (1, 3, 2, 2 / 7)
    long = max(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    print(json.dumps(dict(paragraphs=len(rows), characters=len(gold), windows=len(windows),
                          padding=totals["padding"], positives=positives, longest_id=rows[long]["row"],
                          longest_windows=[(w.start, w.stop) for w in windows if w.row == long],
                          ignored_overlap=sum(w.stop-w.start for w in windows) - len(gold),
                          mean_smoke_loss=loss_sum / len(gold), perfect=perfect, all_zero=zeros,
                          mixed=mixed, random_model=micro_f1(gold, pred)), indent=2))


if __name__ == "__main__":
    main()
