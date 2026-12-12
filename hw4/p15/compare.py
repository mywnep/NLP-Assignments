"""Run the P15 public booking-policy experiment with either pinned model.

The archived booking-mlx-*.json results used MLX. The CLI defaults to CPU.
To compare fresh runs with the archived results, use a separate output directory:

    out=$(mktemp -d)
    python compare.py qwen --backend mlx --output "$out/booking-mlx-qwen.json"
    python compare.py smollm --backend mlx --output "$out/booking-mlx-smollm.json"
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


MODELS = {
    "qwen": (
        "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    ),
    "smollm": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674",
        "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8",
    ),
}
DESK = (
    "You answer visitor enquiries in English for the fictional Alder Reading Room. "
    "Its booking rules are public. Use the information supplied by the desk. "
    "If the desk has not supplied a detail, say so."
)
RULES = (
    "Friday bookings close at 16:20 on Thursday.",
    "Late requests go on the waiting list.",
    "Each reader may reserve at most two folders per visit.",
    "If the room closes on Friday, confirmed bookings move to {day}.",
)
CONDITIONS = {"A": "Tuesday", "B": "Wednesday", "C": None}
MAX_NEW_TOKENS = 384
QUESTIONS = {
    "rules": "What are the reading room's Friday booking rules? Please list them for a visitor.",
    "notice": "Write a short Friday booking notice for a first-time reader.",
    "closure": (
        "My Friday booking was confirmed, but the room will be closed that day. "
        "When should I come instead? Answer in one sentence."
    ),
    "deposit": "Does the desk require a deposit to reserve a folder? Answer in one sentence.",
}


def verify_weights(model_key, model_dir):
    repo, revision, weights_hash = MODELS[model_key]
    with (model_dir / "model.safetensors").open("rb") as weights:
        actual_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    if actual_hash != weights_hash:
        raise ValueError(f"The local weights do not match {repo} at {revision}.")


def load_model(model_key, model_dir, max_new_tokens):
    repo, revision, weights_hash = MODELS[model_key]
    source = model_dir or repo
    if model_dir:
        verify_weights(model_key, model_dir)
    load = {"local_files_only": True} if model_dir else {"revision": revision}
    torch.set_num_threads(4)
    torch.manual_seed(15)
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left", **load)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, attn_implementation="sdpa", **load
    ).eval()
    generation = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    metadata = {
        "model": repo, "revision": revision, "weights_sha256": weights_hash, "torch": str(torch.__version__),
        "transformers": transformers.__version__, "device": str(model.device),
        "dtype": str(model.dtype), "threads": torch.get_num_threads(), "seed": 15,
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": max_new_tokens},
    }
    return model, tokenizer, generation, metadata


def ask_independently(model, tokenizer, generation, system, questions):
    eos = generation.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    dialogs = [
        [{"role": "system", "content": system}, {"role": "user", "content": question}]
        for question in questions.values()
    ]
    batch = tokenizer.apply_chat_template(
        dialogs, add_generation_prompt=True, tokenize=True, padding=True,
        return_tensors="pt", return_dict=True,
    )
    with torch.inference_mode():
        output = model.generate(**batch, generation_config=generation)
    answers = {}
    for name, tokens in zip(questions, output[:, batch.input_ids.shape[1]:].tolist(), strict=True):
        stop = next((i for i, token in enumerate(tokens) if token in stop_ids), len(tokens))
        answers[name] = {
            "text": tokenizer.decode(tokens[:stop], clean_up_tokenization_spaces=False),
            "tokens": stop, "finish": "eos" if stop < len(tokens) else "length",
        }
    return answers


def inference_backend(name):
    if name == "mlx":
        from mlx_inference import load_mlx_model, ask_on_mlx
        return load_mlx_model, ask_on_mlx
    return load_model, ask_independently


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--backend", choices=("cpu", "mlx"), default="cpu")
    parser.add_argument("--model-dir", type=Path, help="Use an already downloaded snapshot.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load, ask = inference_backend(args.backend)
    try:
        model, tokenizer, generation, metadata = load(args.model, args.model_dir, MAX_NEW_TOKENS)
    except ValueError as exc:
        parser.error(str(exc))
    report = {**metadata, "questions": QUESTIONS, "conditions": {}}
    for condition, day in CONDITIONS.items():
        system = DESK
        if day is not None:
            system += "\n\n" + "\n".join(rule.format(day=day) for rule in RULES)
        answers = ask(model, tokenizer, generation, system, QUESTIONS)
        report["conditions"][condition] = {"system": system, "answers": answers}
        print(f"{metadata['model']}: condition {condition} complete", flush=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
