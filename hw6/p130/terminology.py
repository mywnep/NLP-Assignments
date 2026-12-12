"""Compare English-only term retrieval with supplied terms on the original six items."""

import argparse
import hashlib
import json
import re
from pathlib import Path

# Short term entries, with supporting zero-based rows of correct_translations.json.
# Only the two terms are indexed. No parallel sentence or reference translation is indexed.
BANK = [
    ("terms", "术语", 1221), ("subject field", "主题领域", 1233),
    ("data categories", "数据类别", 1226), ("classes", "类", 764),
    ("notes", "注释", 1373), ("fields", "字段", 1105),
    ("lines", "线", 1575), ("purpose", "目的", 1121),
    ("dictionary", "词典", 1629), ("language", "语言", 1239),
    ("annex", "附录", 910), ("definition", "定义", 317),
    ("lemma", "词目", 1629), ("context", "语境", 1236),
    ("fault", "故障", None), ("effective date", "生效日期", None),
]
# The fixed, correct-material arm is kept separate from the search index.
GOLD = {
    98: [("terms", "术语"), ("subject field", "主题领域")],
    267: [("data categories", "数据类别"), ("classes", "类")],
    341: [("notes", "注释"), ("fields", "字段")],
    359: [("association lines", "关联线")],
    392: [("purpose", "目的"), ("data requirements", "数据要求")],
    424: [("dictionary", "词典"), ("rule set", "规则集")],
}
SYSTEM = "你是技术标准的英中译者。技术标准用语：shall 为“应”，should 为“宜”。保留条件、作用对象、数量及单位。"


def model_metadata(model_dir):
    """Identify a Hub snapshot by its cache path, or a local copy by its contents."""
    directory = Path(model_dir).resolve(strict=True)
    weights = sorted(directory.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No MLX model weights in {directory}")
    files = [directory / "config.json", *weights]
    for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json",
                 "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"):
        if (directory / name).is_file():
            files.append(directory / name)
    hashes = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()

    repo = directory.parent.parent.name
    if (directory.parent.name == "snapshots" and repo.startswith("models--")
            and re.fullmatch(r"[0-9a-f]{40}", directory.name)):
        model = f"{repo.removeprefix('models--').replace('--', '/')}@{directory.name}"
    else:
        fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        model = f"local/{directory.name}@sha256:{fingerprint}"
    return {"model": model, "model_files_sha256": hashes}


def lookup(source):
    matches = []
    for term, zh, row in BANK:
        match = re.search(r"\b" + re.escape(term) + r"\b", source, re.I)
        if match:
            matches.append({"term": term, "zh": zh, "bank_row": row, "start": match.start()})
    matches.sort(key=lambda m: (-len(m["term"].split()), -len(m["term"]), m["start"]))
    return sorted(matches[:2], key=lambda m: m["start"])


def main():
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("first_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.random.seed(7)
    model, tokenizer = load(args.model)
    # MLX-LM 0.28.3 loads both from the same resolved directory, even for a Hub ID.
    metadata = model_metadata(tokenizer.name_or_path)
    sampler = make_sampler(temp=0.0)
    records = []
    for item in json.loads(args.first_run.read_text()):
        idx, source = item["id"], item["source"]
        if idx not in GOLD:
            continue
        hits = lookup(source)
        arms = {"retrieved": [(h["term"], h["zh"]) for h in hits], "given": GOLD[idx]}
        result = {"id": idx, "query": source, "hits": hits}
        for arm, terms in arms.items():
            glossary = "；".join(f"{term}＝{zh}" for term, zh in terms)
            user = f"本条术语表：{glossary}。只写最终译文。\n英文原文：{source}"
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
            parts = list(stream_generate(model, tokenizer, prompt, sampler=sampler, max_tokens=84))
            result[arm] = {"terms": terms, "user": user,
                           "reply": "".join(p.text for p in parts).strip(),
                           "input_tokens": parts[-1].prompt_tokens,
                           "output_tokens": parts[-1].generation_tokens}
        if result["retrieved"]["user"] == result["given"]["user"]:
            assert result["retrieved"]["reply"] == result["given"]["reply"]
        records.append(result)
    assert [r["id"] for r in records] == list(GOLD)
    args.output.write_text(json.dumps({**metadata,
        "seed": 7, "max_new_tokens": 84, "decoding": "greedy", "system": SYSTEM,
        "bank": BANK, "records": records}, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
