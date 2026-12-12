"""Replay L5's evidence handovers with a fixed, slide-supplied retrieval ranking."""

import json
from copy import deepcopy
from datetime import date


def doc(rank, score, section, **fields):
    return {"rank": rank, "score": score, "section": section,
            "known": "2026-08-01", "region": "LW", "role": "both", "kind": "formal", **fields}


DOCS = {
    "S-LW-819": doc(1, 26, "§1–2", event="2026-08-20", device="MX-72", fault="F17",
                    warranty="expired", parts=4800, labor=1200),
    "C-240-A1": doc(2, 21, "§1–3", known="2026-08-22", role="reviewer", device="MX-72",
                    start="2026-08-15", fault="M2", warranty="expired", covers=["parts"], payer="集团"),
    "W-LW-v2": doc(3, 19, "§2", transition_end="2026-07-15", signed_before="2026-07-01"),
    "W-LW-v1": doc(4, 18, "§4", performer="集团授权维修点", parts="客户", labor="客户"),
    "C-240": doc(5, 15, "§7", role="reviewer", signed="2026-06-25", effective="2026-07-10"),
    "P-MX72-r3": doc(6, 11, "§6", faults={"F17": "M2"}),
    "FAQ-MX72-11": doc(7, 10, "旧 FAQ", kind="reference"),
    "REG-C240": doc(8, 6, "r.3", known="2026-08-24", role="reviewer", requires="C-240-A1"),
    "A1-DRAFT": doc(9, 0, "草案", kind="draft"),
    "OTHER-REGION": doc(10, 0, "外区附件", region="OTHER"),
}
A1 = "C-240-A1"


def evaluate(pack, role, all_fees=False):
    if role != "reviewer":
        return {"status": "refer_to_reviewer"}
    if "REG-C240" not in pack:
        return {"status": "registry_unconfirmed"}
    required = pack["REG-C240"]["requires"]
    missing = sorted({required, "C-240", "W-LW-v2", "W-LW-v1", "P-MX72-r3", "S-LW-819"} - pack.keys())
    if missing:
        return {"status": "missing_required_evidence", "missing": missing}
    contract, transition = pack["C-240"], pack["W-LW-v2"]
    if not (contract["signed"] < transition["signed_before"]
            and contract["effective"] <= transition["transition_end"]):
        return {"status": "requires_v2_review"}
    base, item, annex = pack["W-LW-v1"], pack["S-LW-819"], pack[required]
    active = (item["device"] == annex["device"] and item["warranty"] == annex["warranty"]
              and pack["P-MX72-r3"]["faults"].get(item["fault"]) == annex["fault"]
              and date.fromisoformat(item["event"]) >= date.fromisoformat(annex["start"]))
    result = {"status": "answered", "performer": base["performer"]}
    for key in ("parts", "labor"):
        covered = active and (all_fees or key in annex["covers"])
        result[key] = {"payer": annex["payer"] if covered else base[key], "amount": item[key],
                       "rule": required + " §3" if covered else "W-LW-v1 §4",
                       "amount_source": "S-LW-819 §2"}
    return result


def replay(*, exclude_a1=False, drop_a1=False, cutoff="2026-08-24", role="reviewer",
           event="2026-08-20", all_fees=False):
    docs = deepcopy(DOCS)
    docs["S-LW-819"]["event"] = event
    candidates = [key for key, d in docs.items()
                  if d["known"] <= cutoff and d["region"] == "LW" and d["kind"] in ("formal", "reference")
                  and d["role"] in ("both", role) and not (exclude_a1 and key == A1)]
    candidates.sort(key=lambda key: docs[key]["rank"])
    candidates = candidates[:8]
    pack, dropped = {}, {}
    for key in candidates:
        if docs[key]["kind"] != "formal":
            dropped[key] = "reference_only"
        elif key == A1 and drop_a1:
            dropped[key] = "assembly_drop"
        else:
            pack[key] = docs[key]
    return {"request": {"role": role, "as_of": cutoff, "event": event}, "index_count": len(docs),
            "candidates": candidates, "evidence": pack, "dropped": dropped,
            "answer": evaluate(pack, role, all_fees)}


def main():
    runs = {
        "normal": replay(), "retrieval_fault": replay(exclude_a1=True),
        "assembly_fault": replay(drop_a1=True), "historical": replay(cutoff="2026-08-21"),
        "frontline": replay(role="frontline"), "before_effective": replay(event="2026-08-14"),
        "on_effective": replay(event="2026-08-15"), "reader_fault": replay(all_fees=True),
    }
    assert [(len(r["candidates"]), len(r["evidence"])) for r in list(runs.values())[:5]] == [
        (8, 7), (7, 6), (8, 6), (6, 5), (5, 4)]
    normal = runs["normal"]
    assert runs["retrieval_fault"]["evidence"] == runs["assembly_fault"]["evidence"]
    assert runs["historical"]["answer"]["status"] == "registry_unconfirmed"
    assert runs["frontline"]["answer"] == {"status": "refer_to_reviewer"}
    assert normal["answer"]["parts"]["payer"] == runs["on_effective"]["answer"]["parts"]["payer"] == "集团"
    assert runs["before_effective"]["answer"]["parts"]["payer"] == "客户"
    assert normal["answer"]["labor"]["payer"] == "客户"
    assert runs["reader_fault"]["evidence"] == normal["evidence"]
    assert runs["reader_fault"]["answer"]["labor"]["payer"] == "集团"
    print(json.dumps(runs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
