"""清洗已解压的 1998 年 1–6 月人民日报分词语料。运行：python3 hw1/clean_corpus.py"""

import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "files" / "1998-上半年-带音"
OUTPUT = HERE / "cleaned"
ROW_ID = re.compile(r"[0-9]{8}-[0-9]{2}-[0-9]{3}-[0-9]{3}")
PINYIN = re.compile(r"\{[a-zA-ZüÜv:0-9]+\}")
PHOTO = re.compile(r"(?<!\S)（ (?:附 )?图片(?: \d+ 张)? ）(?!\S)")
BAD_BYTE = re.compile(r"[\udc80-\udcff]")
# 核对六个月原文后确认的残缺姓名，第二个词保留无法解码的原始字节。
DAMAGED_NAMES = {("吴", "建\udcad"), ("潘", "\udcad")}
# 这批语料中独立成词的版面分隔符、项目符号和署名标记。
LAYOUT = {"〓", "●", "▲", "△", "※", "□"}


def clean_month(path, corpus, issues, counts):
    with path.open(encoding="gb18030", errors="surrogateescape") as source:
        for line_no, line in enumerate(source, 1):
            fields = line.split()
            if not fields:
                continue
            row_id, *words = fields
            if not ROW_ID.fullmatch(row_id):
                raise ValueError(f"{path.name}:{line_no} 缺少行首编号")
            counts["原始非空行"] += 1
            body, n = PINYIN.subn("", " ".join(words))
            counts["注音"] += n
            body, n = PHOTO.subn("", body)
            counts["配图说明"] += n
            segment = []
            tokens = body.split()
            for i, word in enumerate(tokens):
                if word in LAYOUT:
                    counts["版面符号"] += 1
                elif BAD_BYTE.search(word):
                    raw_hex = word.encode("gb18030", "surrogateescape").hex(" ")
                    visible = BAD_BYTE.sub("�", word)
                    removed = visible
                    if i and (tokens[i - 1], word) in DAMAGED_NAMES:
                        removed = segment.pop() + " " + visible
                    issues.write(f"{path.name}\t{line_no}\t{row_id}\t{removed}\t{raw_hex}\n")
                    counts["受损词"] += 1
                else:
                    segment.append(word)
            if segment:
                counts["输出 token"] += len(segment)
                corpus.write(" ".join(segment) + "\n")
                counts["输出行"] += 1


def main():
    OUTPUT.mkdir(exist_ok=True)
    counts = Counter()
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        text = Path(scratch) / "people_daily_1998H1.txt"
        log = Path(scratch) / "decode_issues.tsv"
        with text.open("w", encoding="utf-8") as corpus, log.open("w", encoding="utf-8") as issues:
            issues.write("文件\t行号\t原文编号\t删除内容\t受损词的原始字节(hex)\n")
            for month in range(1, 7):
                clean_month(SOURCE / f"1998-{month:02}-2003版-带音.txt", corpus, issues, counts)
        for result in (text, log):
            result.replace(OUTPUT / result.name)
    for label, count in counts.items():
        print(f"{label}：{count:,}")


if __name__ == "__main__":
    main()
