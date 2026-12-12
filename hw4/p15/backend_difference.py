"""Inspect the first different generated token in SmolLM2's C_internal copy response."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from compare import load_model


HERE = Path(__file__).resolve().parent


def cpu_step(model_dir, dialogs, row, step, cap):
    import torch

    model, tokenizer, config, _ = load_model("smollm", model_dir, cap)
    batch = tokenizer.apply_chat_template(dialogs, add_generation_prompt=True, tokenize=True,
                                         padding=True, return_tensors="pt", return_dict=True)
    with torch.inference_mode():
        output = model.generate(**batch, generation_config=config, max_new_tokens=step + 1,
                                return_dict_in_generate=True, output_scores=True)
    emitted = output.sequences[row, batch.input_ids.shape[1]:].tolist()
    logprobs = torch.log_softmax(output.scores[step][row].float(), dim=-1).tolist()
    return emitted, logprobs


def mlx_step(model_dir, dialogs, row, step, cap):
    from mlx_inference import load_mlx_model
    from mlx_lm.generate import BatchGenerator

    model, tokenizer, (_, stop), _ = load_mlx_model("smollm", model_dir, cap)
    prompts = [tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=True) for chat in dialogs]
    batch = BatchGenerator(model, max_tokens=cap, stop_tokens=stop,
                           prefill_batch_size=len(prompts), completion_batch_size=len(prompts))
    target_uid = batch.insert(prompts)[row]
    emitted = []
    for _ in range(step + 1):
        response = next(r for r in batch.next() if r.uid == target_uid)
        emitted.append(response.token)
    return emitted, response.logprobs.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    paths = [HERE / "instructions-smollm.json", HERE / "instructions-mlx-smollm.json"]
    cpu, mlx = [json.loads(path.read_text()) for path in paths]
    condition = "C_internal"
    question = "copy"
    assert list(cpu['questions'].items()) == list(mlx['questions'].items())
    row = list(cpu['questions']).index(question)
    system = cpu['conditions'][condition]['system']
    assert system == mlx['conditions'][condition]['system']
    assert cpu['weights_sha256'] == mlx['weights_sha256']
    caps = [run['generation']['max_new_tokens'] for run in (cpu, mlx)]
    assert caps[0] == caps[1]
    answers = [run['conditions'][condition]['answers'][question]['text'] for run in (cpu, mlx)]
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in answers]
    step = next(i for i, (a, b) in enumerate(zip(*ids)) if a != b)
    candidates = [sequence[step] for sequence in ids]
    dialogs = [[{'role': 'system', 'content': system}, {'role': 'user', 'content': q}]
               for q in cpu['questions'].values()]
    result = {'model': cpu['model'], 'condition': condition, 'question': question,
              'step_1_based': step + 1, 'common_prefix': tokenizer.decode(ids[0][:step]), 'backends': {}}
    for name, score, expected in zip(('torch_cpu', 'mlx_metal'), (cpu_step, mlx_step), ids, strict=True):
        emitted, logprobs = score(args.model_dir, dialogs, row, step, caps[0])
        if emitted != expected[:step + 1]:
            raise RuntimeError(f'{name} did not reproduce the saved tokens through the first difference.')
        result['backends'][name] = {
            'selected_id': emitted[-1], 'selected_text': tokenizer.decode([emitted[-1]]),
            'candidates': [{'id': token, 'text': tokenizer.decode([token]),
                            'log_probability': logprobs[token],
                            'rank_with_ties': 1 + sum(x > logprobs[token] for x in logprobs)}
                           for token in candidates],
        }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
