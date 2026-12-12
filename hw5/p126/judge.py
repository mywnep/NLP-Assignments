"""Run the P126 paired preference comparison with local BF16 checkpoints and MLX."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "qwen": (
        "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    ),
    "smollm": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674",
        "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CHECKPOINTS)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo, revision, expected_hash = CHECKPOINTS[args.model]
    with (args.model_dir / "model.safetensors").open("rb") as stream:
        weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights_hash != expected_hash:
        raise ValueError(f"Checkpoint does not match {repo} at {revision}")
    source = (ROOT / "对照材料.json").read_bytes()
    protocol = json.loads(source)
    mx.set_default_device(mx.gpu)
    model, tokenizer = load(str(args.model_dir.resolve()))
    eos = json.loads((args.model_dir / "generation_config.json").read_text())["eos_token_id"]
    for token_id in eos if isinstance(eos, list) else [eos]:
        tokenizer.add_eos_token(tokenizer.convert_ids_to_tokens(token_id))
    sampler = make_sampler(temp=0)
    rows = []
    for case in protocol["cases"]:
        for criterion, rule in protocol["criteria"].items():
            for first in ("uncertainty", "action"):
                second = "action" if first == "uncertainty" else "uncertainty"
                prompt = (f"Source note: {case['source']}\n\nReply A: {case[first + '_reply']}\n"
                          f"Reply B: {case[second + '_reply']}\n\n{rule}\nAnswer A or B.")
                messages = [{"role": "system", "content": protocol["system"]},
                            {"role": "user", "content": prompt}]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                response = generate(model, tokenizer, prompt=ids, sampler=sampler, max_tokens=12, verbose=False)
                match = re.fullmatch(r"\s*([AB])[.)]?\s*", response)
                choice = {"A": first, "B": second}[match[1]] if match else None
                rows.append({"case": case["id"], "criterion": criterion, "first": first,
                             "prompt": prompt, "response": response, "choice": choice})
    output = args.output or ROOT / f"{args.model}.json"
    result = {"model": repo, "revision": revision, "weights_sha256": weights_hash,
              "protocol_sha256": hashlib.sha256(source).hexdigest(),
              "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "device": str(mx.default_device()),
              "decoding": "greedy", "max_new_tokens": 12, "rows": rows}
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(output)
    print(repo, len(rows), output)


if __name__ == "__main__":
    main()
