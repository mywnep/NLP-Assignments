"""Run the P137 representation and newspaper page classification experiments."""
import argparse
import hashlib
import json
import platform
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import gensim
import numpy as np
import scipy
import sklearn
from gensim.models import FastText, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
PARAMETERS = dict(vector_size=64, window=5, min_count=3, sg=1, negative=5,
                  epochs=6, seed=137, workers=1)
SUBWORDS = dict(min_n=1, max_n=3, bucket=50000)
PAGE_SETS = [('01', '06'), ('01', '02', '06', '08')]


@dataclass
class Article:
    key: str
    paragraphs: list
    words: list

    @property
    def page(self):
        return self.key.split('-')[1]

    @property
    def day(self):
        return int(self.key[6:8])


def load_month(path, month):
    articles = {}
    seen_rows = set()
    duplicates = 0
    with path.open(encoding='gb18030', errors='surrogateescape') as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            row, *raw = fields
            if not re.fullmatch(month + r'\d{2}-\d{2}-\d{3}-\d{3}', row):
                raise ValueError(f'Unexpected row ID {row}')
            record = (row, tuple(raw))
            if record in seen_rows:
                duplicates += 1
                continue
            seen_rows.add(record)
            key = row.rsplit('-', 1)[0]
            text = re.sub(r'\{[a-zA-ZüÜv:0-9]+\}', '', ' '.join(raw))
            text = re.sub(r'（ (?:附 )?图片(?: \S+ 张)? ）', '', text)
            tokens = [unicodedata.normalize('NFKC', word) for word in text.split()]
            tokens = [w for w in tokens if any(c.isalpha() for c in w)
                      and not re.search(r'[\udc80-\udcff]', w)]
            articles.setdefault(key, [])
            if tokens:
                articles[key].append(tokens)
    result = []
    seen_docs = set()
    short = repeated = 0
    for key, paragraphs in sorted(articles.items()):
        words = [w for row in paragraphs for w in row]
        if len(words) < 20:
            short += 1
            continue
        signature = hashlib.sha256(' '.join(words).encode()).digest()
        if signature in seen_docs:
            repeated += 1
            continue
        seen_docs.add(signature)
        result.append(Article(key, paragraphs, words))
    stats = dict(raw_articles=len(articles), duplicate_rows=duplicates, short=short,
                 duplicate_articles=repeated, kept=len(result),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result, stats


def sentences(docs):
    return [row for doc in docs for row in doc.paragraphs]


def fit_vectors(rows):
    return {'Word2Vec': Word2Vec(sentences=rows, **PARAMETERS).wv,
            'FastText': FastText(sentences=rows, **PARAMETERS, **SUBWORDS).wv}


def neighbors(vectors):
    return {name: {word: [[w, round(float(cos), 4)]
                          for w, cos in kv.most_similar(word, topn=5)]
                   for word in ('足球', '银行', '外交') if word in kv.key_to_index}
            for name, kv in vectors.items()}


def mean_vectors(docs, kv, known_only=False):
    features = np.zeros((len(docs), kv.vector_size))
    for i, doc in enumerate(docs):
        counts = Counter(doc.words)
        for word, count in counts.items():
            if word in kv.key_to_index or (not known_only and word in kv):
                features[i] += count * kv[word]
    # L2 normalization makes the sum and the token mean equivalent.
    return normalize(features)


def evaluate(features, splits, docs, pages):
    tr, va, te = [np.array([i for i in ids if docs[i].page in pages]) for ids in splits]
    y = np.array([d.page for d in docs])
    best_score = -1
    for c in (0.1, 1, 10):
        model = LogisticRegression(C=c, class_weight='balanced', max_iter=1000)
        model.fit(features[tr], y[tr])
        score = f1_score(y[va], model.predict(features[va]), average='macro', labels=pages)
        if score > best_score:
            best, best_score, best_c = model, score, c
    pred = best.predict(features[te])
    return dict(C=best_c, valid_macro_f1=best_score,
                accuracy=accuracy_score(y[te], pred),
                macro_f1=f1_score(y[te], pred, average='macro', labels=pages),
                confusion=confusion_matrix(y[te], pred, labels=pages).tolist(),
                errors=[dict(id=docs[i].key, actual=y[i], predicted=p)
                        for i, p in zip(te, pred) if y[i] != p])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'files' / '1998-上半年-带音')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    jan, jc = load_month(args.data / '1998-01-2003版-带音.txt', '199801')
    feb, fc = load_month(args.data / '1998-02-2003版-带音.txt', '199802')
    feb_rows = sentences(feb)
    output = dict(python=platform.python_version(), gensim=gensim.__version__,
                  sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  jan=jc, feb=fc, feb_tokens=sum(map(len, feb_rows)),
                  feb_neighbors=neighbors(fit_vectors(feb_rows)))
    splits = [[i for i, d in enumerate(jan) if lo <= d.day <= hi]
              for lo, hi in ((1, 20), (21, 25), (26, 31))]
    train = [jan[i] for i in splits[0]]
    rows = sentences(train)
    vectors = fit_vectors(rows)
    vocab = vectors['Word2Vec'].key_to_index
    test_counts = Counter(w for i in splits[2] if jan[i].page in PAGE_SETS[-1]
                          for w in jan[i].words)
    oov = Counter({w: c for w, c in test_counts.items() if w not in vocab})
    ft = vectors['FastText']
    output.update(train_docs=len(train), train_tokens=sum(map(len, rows)), vocab=len(vocab),
                  test_tokens=sum(test_counts.values()), oov_tokens=sum(oov.values()),
                  oov_nonzero_tokens=sum(c for w, c in oov.items() if np.linalg.norm(ft[w]) > 0),
                  frequent_oov=oov.most_common(8),
                  split_counts=[dict(Counter(jan[i].page for i in ids)) for ids in splits])
    # Presegmented tokens; fit IDF and vocabulary on the same training dates as embeddings.
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=2)
    tfidf.fit(' '.join(d.words) for d in train)
    features = {'TF-IDF': tfidf.transform(' '.join(d.words) for d in jan)}
    features.update({name: mean_vectors(jan, kv) for name, kv in vectors.items()})
    # Keep training and validation unchanged to isolate OOV use at inference.
    masked = features['FastText'].copy()
    masked[splits[2]] = mean_vectors([jan[i] for i in splits[2]], ft, known_only=True)
    features['FastText-known-only-test'] = masked
    output['tasks'] = {'/'.join(pages): {name: evaluate(x, splits, jan, pages)
                                        for name, x in features.items()} for pages in PAGE_SETS}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n',
                           encoding='utf-8')


if __name__ == '__main__':
    main()
