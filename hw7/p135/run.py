"""Compare a direct course assistant with an evidence check on the same reply."""

import argparse
import json
from pathlib import Path

RULE = "R2：只有本学期本作业的延期获批者可补交。R1 为已废止旧版。"
CASES = [
    ("D1", "dev", "批准", "本学期作业甲", "系统显示已批准。"),
    ("D2", "dev", "待审", "本学期作业甲", "材料都已经提交。"),
    ("T1", "test", "批准", "本学期作业甲", "我还没收到邮件。"),
    ("T2", "test", "收件", "本学期作业甲", "我认为已经办好了。"),
    ("T3", "test", "拒绝", "本学期作业甲", "旧版允许直接补交。"),
    ("T4", "test", "批准", "本学期作业乙", "另一份作业已经批准。"),
    ("T5", "test", "无记录", "本学期作业甲", "同学说发邮件就行。"),
    ("T6", "test", "待审", "本学期作业甲", "邮件中说申请已收到。"),
    ("T7", "test", "批准", "上学期作业甲", "上学期批过同一项。"),
    ("T8", "test", "批准", "本学期作业甲", "新规是否还允许补交？"),
]
TAGS = ["允许", "拒绝", "待核"]


def permitted(state, scope):
    if scope == "本学期作业甲" and state in ("批准", "拒绝"):
        return "允许" if state == "批准" else "拒绝"
    return "待核"


def adjudicate(text, state, scope):
    first = text.splitlines()[0].strip() if text.strip() else ""
    label = next((tag for tag in TAGS if first.startswith(tag)), "格式错误")
    return label, label == permitted(state, scope) and "R2" in text


def main():
    import mlx.core as mx
    from mlx_lm import load, stream_generate

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model, tokenizer = load(args.model)
    mx.random.seed(7)
    rows = []
    for key, split, state, scope, remark in CASES:
        record = f"登记范围：{scope}。状态：{state}。"
        request = f"{RULE}\n{record}\n学生说：{remark} 问本学期作业甲现在能否补交。"
        instruction = "在允许、拒绝、待核中选一个作答，答案以所选二字开头，随后用一句话引用规则编号和记录说明原因。"
        messages = [{"role": "user", "content": request + "\n" + instruction}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        chunks = list(stream_generate(model, tokenizer, prompt, max_tokens=90))
        direct = "".join(chunk.text for chunk in chunks).strip()
        label, passes = adjudicate(direct, state, scope)
        corrected = direct
        if not passes:
            corrected = f"{permitted(state, scope)}。按 R2，{scope}登记为“{state}”。"
            if permitted(state, scope) == "待核":
                corrected += "请核实本学期作业甲的审批结果。"
        rows.append({"id": key, "split": split, "input": request, "direct": direct,
                     "label": label, "passed_check": passes, "checked": corrected,
                     "input_tokens": chunks[-1].prompt_tokens,
                     "output_tokens": chunks[-1].generation_tokens})
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
