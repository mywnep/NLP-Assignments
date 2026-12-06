"""Display masked translations or recalculate paired scores from the recorded judgements."""

import argparse
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LABEL = re.compile(r"(?im)^[ \t*#]*(?:final\s+|english\s+)?translation[ \t*]*:[ \t*]*")


def final_text(task, reply):
    if task == "p66":
        return LABEL.split(reply)[-1].strip()
    return reply.strip()


def read_rows(task, split):
    folder = ROOT / task
    protocol_data = (folder / "protocol.json").read_bytes()
    protocol = json.loads(protocol_data)
    results = json.loads((folder / f"{split}.json").read_text())
    assert results["settings"]["protocol_sha256"] == hashlib.sha256(protocol_data).hexdigest()
    cases = [c for c in protocol["cases"] if c["split"] == split]
    assert len(results["rows"]) == len(cases) * len(protocol["variants"])
    for case in cases:
        rows = [r for r in results["rows"] if r["case"] == case["id"]]
        assert {r["variant"] for r in rows} == set(protocol["variants"])
        for r in rows:
            instruction = protocol["variants"][r["variant"]].format(**case)
            assert r["prompt"] == protocol["template"].format(instruction=instruction, **case)
        rows.sort(key=lambda r: hashlib.sha256(f"{task}/{split}/{case['id']}/{r['variant']}".encode()).digest())
        if task == "p66":
            counts = {r["variant"]: r["input_tokens"] for r in rows}
            assert counts["relations"] == counts["length"]
        yield case, rows


def show_blind(task, split, selected):
    for case, rows in read_rows(task, split):
        if selected and case["id"] not in selected:
            continue
        print(f"\n{case['id']}　{case['source'].replace(chr(10), ' / ')}")
        print(" | ".join(case["checks"]))
        for index, r in enumerate(rows):
            reply = final_text(task, r["reply"]).replace("\n", " ⏎ ")
            print(f"{chr(65 + index)}  {reply}")


def graded_rows(task, split):
    ratings = json.loads((ROOT / task / "ratings.json").read_text())[split]
    expected_cases = set()
    for case, rows in read_rows(task, split):
        expected_cases.add(case["id"])
        scores = ratings[case["id"]]
        assert len(rows) == len(scores)
        seen = {}
        for i, (row, value) in enumerate(zip(rows, scores)):
            assert len(value) == (3 if task == "p66" else 6) and set(value) <= {"0", "1"}
            translation = final_text(task, row["reply"])
            if translation in seen and seen[translation] != value:
                raise ValueError(f"Inconsistent ratings of identical translations in {case['id']}")
            seen[translation] = value
            if task == "p89" and value[4] == "1":
                assert len(translation.splitlines()) == len(case["source"].splitlines())
                assert not re.search(r"[\u4e00-\u9fff]", translation)
            yield {**row, "group": case["group"], "score": [int(x) for x in value],
                   "mask": chr(65 + i), "translation": translation}
    assert set(ratings) == expected_cases


def summarize(task, rows):
    main_size = 2 if task == "p66" else 4
    base = {r["case"]: r for r in rows if r["variant"] == "direct"}
    for variant in dict.fromkeys(r["variant"] for r in rows):
        same = [r for r in rows if r["variant"] == variant]
        gains = losses = 0
        for r in same:
            for old, new in zip(base[r["case"]]["score"][:main_size], r["score"][:main_size]):
                gains += old < new
                losses += old > new
        print(json.dumps({
            "variant": variant, "n": len(same), "columns": list(map(sum, zip(*(r["score"] for r in same)))),
            "meaning": sum(sum(r["score"][:main_size]) for r in same), "gains": gains, "losses": losses,
            "all_meaning": sum(all(r["score"][:main_size]) for r in same),
            "input": sum(r["input_tokens"] for r in same), "output": sum(r["output_tokens"] for r in same),
            "seconds": round(sum(r["seconds"] for r in same), 2),
            "stops": sum(r["finish"] == "stop" for r in same)
        }, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["p66", "p89"])
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("view", choices=["blind", "details", "summary"])
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    if args.view == "blind":
        show_blind(args.task, args.split, args.cases)
        return
    rows = [r for r in graded_rows(args.task, args.split) if not args.cases or r["case"] in args.cases]
    if args.view == "details":
        for r in rows:
            print(r["case"], r["mask"], r["variant"], "".join(map(str, r["score"])), r["translation"])
    else:
        for group in ["all"] + list(dict.fromkeys(r["group"] for r in rows)):
            print(group)
            summarize(args.task, rows if group == "all" else [r for r in rows if r["group"] == group])


if __name__ == "__main__":
    main()
