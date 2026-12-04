"""Fine-tune Chinese BERT for P68 punctuation restoration on one GPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import (
    BertForTokenClassification, BertTokenizerFast, DataCollatorForTokenClassification,
    Trainer, TrainerCallback, TrainingArguments, set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from batching import TokenBudgetBatches
from alignment import character_pieces
from prepare import LABELS

HERE = Path(__file__).resolve().parent
HORIZON = 5
IGNORE = -100


class ParagraphBlocks(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer):
        self.blocks = []

        def append_block(ids, labels):
            self.blocks.append((
                np.array([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id], dtype=np.int32),
                np.array([IGNORE, *labels, IGNORE], dtype=np.int8),
            ))

        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                ids, labels = [], []
                for group, label in zip(character_pieces(row["text"], tokenizer),
                                        row["labels"], strict=True):
                    if len(ids) + len(group) > 510:
                        append_block(ids, labels)
                        ids, labels = [], []
                    ids.extend(group)
                    labels.extend([int(label)] + [IGNORE] * (len(group) - 1))
                if ids:
                    append_block(ids, labels)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        ids, labels = self.blocks[idx]
        return {"input_ids": ids.tolist(), "labels": labels.tolist()}


def scores(tp, fp, fn):
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return float(precision), float(recall), float(2 * tp / max(1, 2 * tp + fp + fn))


def metrics(output):
    active = output.label_ids != IGNORE
    gold = output.label_ids[active]
    pred = output.predictions[active]
    correct = pred == gold
    precision, recall, f1 = scores(
        np.sum(correct & (gold > 0)), np.sum(~correct & (pred > 0)), np.sum(~correct & (gold > 0)))
    result = {"punct_precision": precision, "punct_recall": recall, "punct_f1": f1}
    end_gold = np.isin(gold, [2, 3, 4])
    end_pred = np.isin(pred, [2, 3, 4])
    result["boundary_f1"] = scores(np.sum(end_gold & end_pred), np.sum(~end_gold & end_pred),
                                   np.sum(end_gold & ~end_pred))[2]
    for key, mark in LABELS.items():
        if mark:
            g, p = gold == int(key), pred == int(key)
            result[f"f1_{mark}"] = scores(np.sum(g & p), np.sum(~g & p), np.sum(g & ~p))[2]
            result[f"support_{mark}"] = int(g.sum())
    result["punct_macro_f1"] = float(np.mean([result[f"f1_{mark}"] for mark in LABELS.values() if mark]))
    return result


class ExperimentTrainer(Trainer):
    def get_train_dataloader(self):
        budget = self.model.config.p68_token_budget
        if not budget:
            return super().get_train_dataloader()
        if self.accelerator.num_processes != 1:
            raise ValueError("The token-budget sampler supports one training process")
        lengths = [len(ids) for ids, _ in self.train_dataset.blocks]
        sampler = TokenBudgetBatches(lengths, budget, self.args.data_seed)
        loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_sampler=sampler, collate_fn=self.data_collator,
            pin_memory=self.args.dataloader_pin_memory)
        return self.accelerator.prepare(loader)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weight = self.model.config.p68_rare_weight
        if weight == 1.0:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.float().reshape(-1, len(LABELS))
        weights = logits.new_ones(len(LABELS))
        weights[[4, 5]] = weight  # Exclamation mark and semicolon
        loss = torch.nn.functional.cross_entropy(logits, labels.reshape(-1),
                                                 weight=weights, ignore_index=IGNORE)
        return (loss, outputs) if return_outputs else loss


class StopAtEpoch(TrainerCallback):
    def __init__(self, epoch):
        self.epoch = epoch

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch >= self.epoch:
            control.should_training_stop = True
        return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3, choices=range(1, HORIZON + 1),
                        help="Total epochs to reach, including epochs already completed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--batch-size", type=int, default=16)
    group.add_argument("--token-budget", type=int)
    parser.add_argument("--rare-weight", type=float, default=1.0,
                        help="Cross-entropy weight for semicolons and exclamation marks")
    parser.add_argument("--model", default="google-bert/bert-base-chinese")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Use FP32 on CPU for a small pipeline check")
    args = parser.parse_args()
    if args.token_budget is not None and args.token_budget < 512:
        parser.error("--token-budget must fit a 512-token block")
    if not np.isfinite(args.rare_weight) or args.rare_weight <= 0:
        parser.error("--rare-weight must be finite and positive")
    name = "bert-base"
    if args.token_budget:
        name += f"-tokens{args.token_budget}"
    if args.rare_weight != 1:
        name += f"-rare{args.rare_weight:g}"
    if args.output is None:
        args.output = HERE / "runs" / name
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("GPU training requires CUDA with BF16 support")
    checkpoint = get_last_checkpoint(str(args.output)) if args.output.is_dir() else None
    if args.resume:
        if not checkpoint:
            parser.error("No checkpoint found in --output")
        state = json.loads((Path(checkpoint) / "trainer_state.json").read_text())
        if state["epoch"] >= args.epochs:
            parser.error("The latest checkpoint already reached the requested epoch")
        if state.get("train_batch_size") != args.batch_size:
            parser.error("Use the original batch size when resuming the learning-rate schedule")
    elif args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is in use. Select another --output or use --resume")

    set_seed(68)
    source = checkpoint if args.resume else args.model
    tokenizer = BertTokenizerFast.from_pretrained(source)
    labels = {int(k): v or "NONE" for k, v in LABELS.items()}
    model = BertForTokenClassification.from_pretrained(
        source, num_labels=len(labels), id2label=labels, label2id={v: k for k, v in labels.items()})
    if args.resume and (getattr(model.config, "p68_token_budget", None) != args.token_budget
                        or getattr(model.config, "p68_rare_weight", 1.0) != args.rare_weight):
        parser.error("Resume with the checkpoint's original token budget and loss weights")
    model.config.p68_token_budget = args.token_budget
    model.config.p68_rare_weight = args.rare_weight
    selection = "punct_macro_f1" if (args.token_budget or args.rare_weight != 1) else "punct_f1"
    training = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=HORIZON, learning_rate=2e-5,
        lr_scheduler_type="linear", optim="adamw_torch", weight_decay=0.01,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        bf16=not args.cpu, use_cpu=args.cpu, seed=68, data_seed=68,
        eval_strategy="epoch", save_strategy="epoch", logging_steps=50,
        load_best_model_at_end=True, metric_for_best_model=selection, greater_is_better=True,
        report_to="none", group_by_length=True,
    )
    trainer = ExperimentTrainer(
        model=model, args=training, processing_class=tokenizer,
        train_dataset=ParagraphBlocks(args.data / "train.jsonl", tokenizer),
        eval_dataset=ParagraphBlocks(args.data / "validation.jsonl", tokenizer),
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        preprocess_logits_for_metrics=lambda logits, _: logits.argmax(dim=-1),
        compute_metrics=metrics, callbacks=[StopAtEpoch(args.epochs)],
    )
    trainer.train(resume_from_checkpoint=checkpoint if args.resume else None)
    print(f"Best validation checkpoint: {trainer.state.best_model_checkpoint}")


if __name__ == "__main__":
    main()
