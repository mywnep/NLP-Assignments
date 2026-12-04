"""Evaluate P68 token classification on the Metal GPU with native MLX mixed BF16."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from train import HERE, IGNORE, ParagraphBlocks, metrics


class BertInference:
    """Hugging Face BERT parameter names, with dropout disabled for inference."""
    def __init__(self, checkpoint, dtype):
        self.config = json.loads((checkpoint / "config.json").read_text())
        assert self.config["hidden_act"] == "gelu" and self.config["position_embedding_type"] == "absolute"
        self.weights = mx.load(str(checkpoint / "model.safetensors"))
        self.dtype = dtype
        for key in self.weights:
            if key.startswith("classifier.") or (key.startswith("bert.encoder.") and ".LayerNorm." not in key):
                self.weights[key] = self.weights[key].astype(dtype)
        mx.eval(self.weights)

    def linear(self, x, name):
        return mx.addmm(self.weights[name + ".bias"], x.astype(self.dtype),
                        self.weights[name + ".weight"].T)

    def norm(self, x, name):
        return mx.fast.layer_norm(x.astype(mx.float32), self.weights[name + ".weight"],
                                  self.weights[name + ".bias"], self.config["layer_norm_eps"])

    def __call__(self, ids, mask):
        prefix = "bert.embeddings."
        w = self.weights
        x = w[prefix + "word_embeddings.weight"][ids] + w[prefix + "token_type_embeddings.weight"][0]
        x = x + w[prefix + "position_embeddings.weight"][:ids.shape[1]]
        x = self.norm(x, prefix + "LayerNorm")
        batch, length, hidden = x.shape
        heads = self.config["num_attention_heads"]
        dim = hidden // heads
        for i in range(self.config["num_hidden_layers"]):
            layer = f"bert.encoder.layer.{i}."
            q, k, v = [self.linear(x, layer + "attention.self." + key)
                       .reshape(batch, length, heads, dim).transpose(0, 2, 1, 3)
                       for key in ("query", "key", "value")]
            context = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim ** -0.5,
                                                          mask=mask[:, None, None, :])
            context = context.transpose(0, 2, 1, 3).reshape(batch, length, hidden)
            x = self.norm(x + self.linear(context, layer + "attention.output.dense"),
                          layer + "attention.output.LayerNorm")
            mid = nn.gelu(self.linear(x, layer + "intermediate.dense"))
            x = self.norm(x + self.linear(mid, layer + "output.dense"), layer + "output.LayerNorm")
        return self.linear(x, "classifier")


def collate(data, indices, pad_id):
    width = (max(len(data.blocks[i][0]) for i in indices) + 7) // 8 * 8
    ids = np.full((len(indices), width), pad_id, np.int32)
    mask = np.zeros_like(ids, dtype=bool)
    labels = np.full_like(ids, IGNORE)
    for j, i in enumerate(indices):
        tokens, tags = data.blocks[i]
        ids[j, :len(tokens)] = tokens
        mask[j, :len(tokens)] = True
        labels[j, :len(tokens)] = tags
    return ids, mask, labels


def check_forward(checkpoint, ids, mask):
    reference = BertForTokenClassification.from_pretrained(checkpoint, local_files_only=True).float().eval()
    with torch.inference_mode():
        ref = reference(input_ids=torch.tensor(ids).long(), attention_mask=torch.tensor(mask)).logits.numpy()
    # Compare the two FP32 implementations on the same CPU before using Metal kernels.
    with mx.stream(mx.cpu):
        fp32 = BertInference(checkpoint, mx.float32)
        actual = np.array(fp32(mx.array(ids), mx.array(mask)))[mask]
    np.testing.assert_allclose(actual, ref[mask], atol=2e-3, rtol=1e-3)
    return float(np.abs(actual-ref[mask]).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    tok = BertTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    test = HERE / "data/test.jsonl"
    digest = hashlib.sha256(test.read_bytes()).hexdigest()
    assert digest == "a7d7dc70d957b0a3e01e0cd329e9a54358d82cc328040fca99df92f5d3f28fe6"
    data = ParagraphBlocks(test, tok)
    ids, mask, _ = collate(data, [0, 1, 10, 70], tok.pad_token_id)
    diff = check_forward(args.checkpoint, ids, mask)
    model = BertInference(args.checkpoint, mx.bfloat16)
    batches = sorted(range(len(data)), key=lambda i: len(data.blocks[i][0]))
    gold, pred = [], []
    for start in range(0, len(batches), 16):
        ids, mask, labels = collate(data, batches[start:start + 16], tok.pad_token_id)
        logits = model(mx.array(ids), mx.array(mask))
        assert logits.dtype == mx.bfloat16
        y = np.array(mx.argmax(logits, axis=-1))
        assert y.shape == labels.shape
        gold.append(labels[labels != IGNORE])
        pred.append(y[labels != IGNORE])
    truth = np.concatenate(gold)
    stats = json.loads((HERE / "data/stats.json").read_text())["splits"]["test"]
    assert np.bincount(truth, minlength=8).tolist() == [stats["label_counts"][str(i)] for i in range(8)]
    m = metrics(SimpleNamespace(label_ids=truth, predictions=np.concatenate(pred)))
    report = dict(checkpoint=str(args.checkpoint), device=mx.device_info()["device_name"], mlx=version("mlx"),
                  dtype="BF16 projections and attention, FP32 embedding/residual/layer norm",
                  batch_size=16, sort="length ascending", blocks=len(data), characters=len(truth),
                  test_sha256=digest, fp32_reference_max_abs_diff=diff, metrics=m)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
