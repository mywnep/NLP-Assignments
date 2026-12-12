"""Generate on Apple Metal with the original BF16 weights and Hugging Face chat template."""

import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from transformers import AutoTokenizer

from compare import MODELS, verify_weights


def load_mlx_model(model_key, model_dir, max_new_tokens):
    mx.set_default_device(mx.gpu)
    mx.random.seed(15)
    from mlx_lm.utils import load_model

    repo, revision, weights_hash = MODELS[model_key]
    if model_dir is None:
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "model.safetensors"]))
    verify_weights(model_key, model_dir)
    model, _ = load_model(model_dir)
    matrix_types = {p.dtype for _, p in tree_flatten(model.parameters()) if p.ndim >= 2}
    if matrix_types != {mx.bfloat16}:
        raise ValueError(f"Expected BF16 model matrices for {repo}, found {matrix_types}.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    generation_config = json.loads((model_dir / "generation_config.json").read_text())
    eos = generation_config["eos_token_id"]
    stop_tokens = {eos} if isinstance(eos, int) else set(eos)
    metadata = {
        "model": repo, "revision": revision, "weights_sha256": weights_hash,
        "backend": "MLX/Metal", "device": str(mx.default_device()), "device_name": mx.device_info()["device_name"],
        "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "transformers": version("transformers"),
        "dtype": "bfloat16", "seed": 15,
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": max_new_tokens,
                       "eos_token_ids": sorted(stop_tokens)},
    }
    return model, tokenizer, (max_new_tokens, stop_tokens), metadata


def ask_on_mlx(model, tokenizer, generation, system, questions):
    from mlx_lm.generate import BatchGenerator

    max_tokens, stop_tokens = generation
    prompts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True,
    ) for question in questions.values()]
    batch = BatchGenerator(model, max_tokens=max_tokens, stop_tokens=stop_tokens,
                           prefill_batch_size=len(prompts), completion_batch_size=len(prompts))
    ids = batch.insert(prompts)
    tokens = {uid: [] for uid in ids}
    finishes = {}
    while responses := batch.next():
        for response in responses:
            if response.finish_reason != "stop":
                tokens[response.uid].append(response.token)
            if response.finish_reason is not None:
                finishes[response.uid] = "eos" if response.finish_reason == "stop" else response.finish_reason
    return {
        name: {"text": tokenizer.decode(tokens[uid], clean_up_tokenization_spaces=False),
               "tokens": len(tokens[uid]), "finish": finishes[uid]}
        for name, uid in zip(questions, ids, strict=True)
    }
