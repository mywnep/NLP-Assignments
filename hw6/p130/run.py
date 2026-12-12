"""Replay the four translation protocols on fixed excerpts from the course data."""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate


DEV = [157, 187]
TEST = [98, 267, 341, 359, 392, 424]
FOLLOWUP = [75, 79, 251, 360, 404, 467]
GLOSSARY = "技术标准用语：shall 为“应”，should 为“宜”。保留条件、作用对象、数量及单位。"
STYLES = [
    "采用自然的中文语序。",
    "先处理句中的条件，再安排主句，保持原义。",
    "从动作及其作用对象入手组织译句，保持原义。",
]


def normalized(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def central_candidate(candidates):
    forms = [normalized(text) for text in candidates]
    scores = [sum(SequenceMatcher(None, form, other, autojunk=False).ratio()
                  for other in forms) for form in forms]
    return scores.index(max(scores))


def flags(source, text):
    """Surface checks defined without reading held-out Chinese references."""
    lower = source.lower()
    out = []
    if "should not" in lower and "不宜" not in text:
        out.append("建议性否定")
    elif "should" in lower and "宜" not in text:
        out.append("建议强度")
    if "shall" in lower and "应" not in text:
        out.append("规定强度")
    if "only" in lower and not re.search("仅|只有|唯有", text):
        out.append("必要条件")
    if "either" in lower and "或" not in text:
        out.append("析取")
    if "two" in lower and not re.search("两|二|2", text):
        out.append("数量")
    if "annex b" in lower and not re.search(r"附录\s*[BbＢ]", text):
        out.append("附录编号")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--chinese-cue", action="store_true",
                        help="Change the final output cue and evaluate fresh excerpts.")
    parser.add_argument("--followup", action="store_true",
                        help="Use the fresh excerpts with the original output cue.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    corpus = json.loads((root / "files/translation_errors.json").read_text())
    model, tokenizer = load(args.model)
    mx.random.seed(7)
    logs = []

    def generate(instruction, source, limit):
        task = instruction + "\n英文原文：" + source
        if args.chinese_cue:
            task += "\n用简体中文作答。请在下方填写中文，不重复英文。"
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": "你是技术标准的英中译者。" + GLOSSARY},
             {"role": "user", "content": task}],
            tokenize=False, add_generation_prompt=True)
        parts = list(stream_generate(model, tokenizer, prompt, max_tokens=limit))
        reply = "".join(part.text for part in parts).strip()
        return {"instruction": instruction, "reply": reply,
                "input_tokens": parts[-1].prompt_tokens, "output_tokens": parts[-1].generation_tokens}

    for idx in DEV + (FOLLOWUP if args.chinese_cue or args.followup else TEST):
        source = corpus[idx]["原始英文句子"]
        direct = generate("将原句译成中文，只写最终译文。", source, 84)
        steps = generate("写两行。第一行列出动作、对象和约束。第二行以“译文：”开头给出完整译文。", source, 120)
        pool = [generate(style + "只输出一份最终中文译文。", source, 84) for style in STYLES]
        translations = [item["reply"] for item in pool]
        central = central_candidate(translations)
        issues = [flags(source, text) for text in translations]
        minimum = min(map(len, issues))
        valid = [i for i, item in enumerate(issues) if len(item) == minimum]
        chosen = valid[central_candidate([translations[i] for i in valid])]
        # Supply the correct terms directly for the fixed-glossary control.
        lookup = None
        if idx == 267:
            lookup = generate("本条术语表：data categories＝数据类别；classes＝类。只写最终译文。", source, 84)
        entry = {"id": idx, "split": "dev" if idx in DEV else "test", "source": source,
                 "direct": direct, "decomposition": steps, "pool": pool,
                 "central_index": central, "checks": issues, "selected_index": chosen, "lookup": lookup}
        logs.append(entry)
        args.output.write_text(json.dumps(logs, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
