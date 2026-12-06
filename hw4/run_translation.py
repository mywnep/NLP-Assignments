"""Run the P66 and P89 paired comparisons with a local Qwen2.5-1.5B-Instruct checkpoint."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


ROOT = Path(__file__).resolve().parent
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
WEIGHTS = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_split(task, split, outdir, model, tokenizer, metadata):
    protocol_file = ROOT / task / "protocol.json"
    protocol_bytes = protocol_file.read_bytes()
    protocol = json.loads(protocol_bytes)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{split}.json"
    settings = dict(metadata, protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    result = {"settings": settings, "rows": []}
    if path.exists():
        result = json.loads(path.read_text())
        if result["settings"] != settings:
            raise ValueError(f"Settings changed for {path}. Use a different --output-root.")
    done = {(r["case"], r["variant"]) for r in result["rows"]}
    variants = list(protocol["variants"])
    cases = [c for c in protocol["cases"] if c["split"] == split]
    sampler = make_sampler(temp=0)
    for index, case in enumerate(cases):
        offset = index % len(variants)
        for variant in variants[offset:] + variants[:offset]:
            if (case["id"], variant) in done:
                continue
            instruction = protocol["variants"][variant].format(**case)
            question = protocol["template"].format(instruction=instruction, **case)
            messages = [{"role": "system", "content": protocol["system"]},
                        {"role": "user", "content": question}]
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            start = perf_counter()
            started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            chunks = []
            for response in stream_generate(model, tokenizer, prompt=ids, max_tokens=256, sampler=sampler):
                chunks.append(response.text)
            row = {"case": case["id"], "variant": variant, "started_utc": started_at,
                   "prompt": question, "reply": "".join(chunks), "input_tokens": len(ids),
                   "output_tokens": response.generation_tokens, "finish": response.finish_reason,
                   "seconds": round(perf_counter() - start, 4)}
            result["rows"].append(row)
            save(path, result)
        print(task, split, case["id"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--tasks", nargs="+", choices=["p66", "p89"], default=["p66", "p89"])
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    folder = args.model_dir.resolve(strict=True)
    with (folder / "model.safetensors").open("rb") as stream:
        weights = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights != WEIGHTS:
        raise ValueError("Unexpected Qwen weights.")
    mx.set_default_device(mx.gpu)
    mx.random.seed(66)
    model, tokenizer = load(str(folder))
    matrices = {str(x.dtype) for _, x in tree_flatten(model.parameters()) if x.ndim >= 2}
    if matrices != {str(mx.bfloat16)}:
        raise ValueError(f"Unexpected matrix dtypes: {matrices}")
    for stop in json.loads((folder / "generation_config.json").read_text())["eos_token_id"]:
        tokenizer.add_eos_token(tokenizer.convert_ids_to_tokens(stop))
    metadata = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "revision": REVISION, "weights_sha256": weights,
        "tokenizer_sha256": hashlib.sha256((folder / "tokenizer.json").read_bytes()).hexdigest(),
        "tokenizer_config_sha256": hashlib.sha256((folder / "tokenizer_config.json").read_bytes()).hexdigest(),
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "transformers": version("transformers"),
        "device": mx.device_info()["device_name"], "dtype": "bfloat16", "decoding": "greedy",
        "max_new_tokens": 256, "eos_token_ids": sorted(tokenizer.eos_token_ids),
        "output_token_count": "generated tokens including the stop token when present",
    }
    for task in args.tasks:
        run_split(task, args.split, args.output_root / task, model, tokenizer, metadata)


if __name__ == "__main__":
    main()
