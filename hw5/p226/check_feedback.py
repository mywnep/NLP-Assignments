"""Replay the pinned verl GSM8K scorer on four fixed replies; calculate the group advantages."""

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path


VERL_COMMIT = "8fdc4d3f202f41461f4de9f42a637228e342668b"
SCORER_SHA256 = "497c6e32b708d0bc8803b5a048ca5983de7756eb9c146abdc56e6f5d28767189"
QUESTION = "Shelf 24 held 18 books and received 6 more. How many books are on it now?"
TARGET = "24"
REPLIES = [
    "18 + 6 = 24\n#### 24",
    "18 + 6 = 24",
    "18 + 6 = 21\n#### 21",
    "There are 21 books on shelf 24",
]


def group_advantages(scores):
    mean = statistics.mean(scores)
    std = statistics.stdev(scores)
    return [round((score - mean) / (std + 1e-6), 6) for score in scores]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verl_checkout", type=Path)
    args = parser.parse_args()
    path = args.verl_checkout / "verl/utils/reward_score/gsm8k.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORER_SHA256:
        raise ValueError("Expected the GSM8K scorer from verl v0.5.0")
    spec = importlib.util.spec_from_file_location("gsm8k_scorer", path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    groups = {}
    for method in ("strict", "flexible"):
        extracted = [scorer.extract_solution(reply, method=method) for reply in REPLIES]
        scores = [scorer.compute_score(reply, TARGET, method=method) for reply in REPLIES]
        groups[method] = {"extracted": extracted, "scores": scores, "advantages": group_advantages(scores)}
    tied_replies = [f"#### {n}" for n in (19, 20, 21, 22)]
    tied = [scorer.compute_score(reply, TARGET) for reply in tied_replies]
    beta = 0.1
    ref = [-2.0, -3.0]
    policy = [-2.2, -3.8]
    delta = (policy[0] - policy[1]) - (ref[0] - ref[1])
    result = {
        "verl_commit": VERL_COMMIT, "scorer_sha256": SCORER_SHA256, "question": QUESTION,
        "target": TARGET, "constructed_replies": REPLIES, "answers_question_correctly": [True, True, False, False],
        "groups": groups, "all_wrong": {"replies": tied_replies, "scores": tied, "advantages": group_advantages(tied)},
        "dpo_formula_check": {"beta": beta, "reference_logps": ref, "policy_logps": policy,
                              "loss_at_reference": round(math.log(2), 6),
                              "loss_at_policy": round(math.log1p(math.exp(-beta * delta)), 6)},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
