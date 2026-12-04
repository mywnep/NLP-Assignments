"""Build paragraph-level punctuation restoration data from the 1998 newspaper corpus."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "files" / "1998-上半年-带音"
MARKS = "，。？！；：、"
LABELS = {str(i): mark for i, mark in enumerate(["", *MARKS])}
DIGITS = {mark: key for key, mark in LABELS.items() if mark}
PINYIN = re.compile(r"\{[a-zA-ZüÜv:0-9]+\}")
PHOTO = re.compile(r"(?<!\S)（ (?:附 )?图片(?: \S+ 张)? ）(?!\S)")
ROW = re.compile(r"(1998\d{4}-\d{2}-\d{3})-\d{3}")
BAD = re.compile(r"[\udc80-\udcff]")
LAYOUT = set("〓●▲△※□")
ASCII_MARKS = {",": "，", "!": "！", "?": "？", ";": "；", ":": "：", ".": "。"}
SPLITS = ("train", "validation", "test")


def split_of(day):
    if day.month < 6:
        return "train"
    return "validation" if day.day <= 15 else "test"


def normalize(body):
    tokens = PHOTO.sub("", PINYIN.sub("", body)).split()
    result = []
    for token in tokens:
        for i, c in enumerate(token):
            # Preserve word-internal numeric separators, e.g. 3.14 or 9:30.
            if (c in "．.：:,，" and 0 < i < len(token) - 1
                    and token[i-1].isdigit() and token[i+1].isdigit()):
                result.append({"．": ".", "：": ":", "，": ","}.get(c, c))
            elif c in ASCII_MARKS or c in MARKS:
                result.append(ASCII_MARKS.get(c, c))
            elif c not in LAYOUT and not unicodedata.category(c).startswith("P"):
                result.append(c)
    return "".join(result)


def encode(target):
    chars, labels = [], []
    for c in target:
        if c in DIGITS:
            if not labels or labels[-1] != "0":
                return None
            labels[-1] = DIGITS[c]
        else:
            chars.append(c)
            labels.append("0")
    return "".join(chars), "".join(labels)


def read_month(path, month, skipped):
    docs = defaultdict(list)
    seen = set()
    with path.open(encoding="gb18030", errors="surrogateescape") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            row, *words = fields
            match = ROW.fullmatch(row)
            if not match or int(row[4:6]) != month:
                raise ValueError(f"{path}:{line_no}: unexpected ID {row}")
            body = " ".join(words)
            if (row, body) in seen:
                skipped["repeated_source_row"] += 1
                continue
            seen.add((row, body))
            if BAD.search(body):
                skipped["damaged_paragraph"] += 1
                continue
            target = normalize(body)
            if not target or not any(c.isalnum() for c in target):
                skipped["empty_or_nonlexical"] += 1
                continue
            pair = encode(target)
            if pair is None:
                skipped["leading_or_stacked_target_marks"] += 1
                continue
            text, labels = pair
            docs[match[1]].append(dict(row=row, line=line_no, text=text,
                                       labels=labels, target=target))
    return docs


def signature(text):
    return hashlib.sha256(text.encode()).digest()


def build(out):
    seen_docs = set()
    para_split = {}
    skipped = Counter()
    hashes = {}
    for month in range(1, 7):
        path = SOURCE / f"1998-{month:02}-2003版-带音.txt"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for doc, rows in sorted(read_month(path, month, skipped).items()):
            day = date.fromisoformat(f"{doc[:4]}-{doc[4:6]}-{doc[6:8]}")
            split = split_of(day)
            key = signature("".join(r["text"] for r in rows))
            if key in seen_docs:
                skipped["duplicate_article"] += 1
                continue
            seen_docs.add(key)
            with (out / f"{split}.jsonl").open("a", encoding="utf8") as dest:
                for row in rows:
                    key = signature(row["text"])
                    if para_split.setdefault(key, split) != split:
                        skipped["paragraph_seen_in_earlier_split"] += 1
                        continue
                    record = dict(article=doc, date=day.isoformat(), **row)
                    dest.write(json.dumps(record, ensure_ascii=False) + "\n")
    return dict(source_sha256=hashes, skipped=dict(skipped), label_map=LABELS)


def verify(out):
    stats = {}
    prior = set()
    for split in SPLITS:
        docs, texts, days = set(), set(), set()
        counts, hist = Counter(), Counter()
        with (out / f"{split}.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                text, labels = r["text"], r["labels"]
                day = date.fromisoformat(r["date"])
                assert split_of(day) == split and day.strftime("%Y%m%d") == r["article"][:8]
                assert r["row"].rsplit("-", 1)[0] == r["article"]
                restored = "".join(c + LABELS[k] for c, k in zip(text, labels, strict=True))
                assert restored == r["target"]
                assert not any(c in MARKS for c in text)
                key = signature(text)
                assert key not in prior
                texts.add(key)
                docs.add(r["article"])
                days.add(day)
                hist.update(labels)
                counts["paragraphs"] += 1
                counts["characters"] += len(text)
                counts["paragraphs_over_512_chars"] += len(text) > 512
        assert len(days) == (151 if split == "train" else 15)
        prior.update(texts)
        stats[split] = dict(**counts, articles=len(docs), first=str(min(days)),
                            last=str(max(days)), label_counts=dict(sorted(hist.items())))
    return stats


if __name__ == "__main__":
    with TemporaryDirectory(dir=HERE) as tmp:
        out = Path(tmp)
        report = build(out)
        report["splits"] = verify(out)
        (out / "stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        dest = HERE / "data"
        dest.mkdir(exist_ok=True)
        for path in out.iterdir():
            path.replace(dest / path.name)
        print(json.dumps(report["splits"], indent=2))
