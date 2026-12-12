"""Bilingual retrieval on course pairs and a controlled tenant/version challenge."""

import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

CANDIDATES, QUERIES = 384, 64
MODELS = ["multilingual-e5-small","Qwen3-Embedding-0.6B"]


def tokens(s):
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]",s.lower())


def bm25(queries, docs):
    bags = [collections.Counter(tokens(doc)) for doc in docs]
    df = collections.Counter(w for b in bags for w in b)
    lens = [sum(b.values()) for b in bags]
    avg = np.mean(lens)
    def score(q, b, n):
        return sum(math.log1p((len(docs)-df[w]+.5)/(df[w]+.5))*b[w]*2.2 /
                   (b[w]+1.2*(.25+.75*n/avg)) for w in set(tokens(q)) if w in b)
    return np.array([[score(q,b,n) for b,n in zip(bags,lens)] for q in queries])


def retrieve_pairs():
    rows=json.loads(Path("correct_translations.json").read_text())
    en_seen,zh_seen=set(),set()
    usable=[]
    for i,r in enumerate(rows):
        en,zh=r["原文"].strip(),r["译文"].strip()
        a,b=" ".join(tokens(en))," ".join(tokens(zh))
        if not (7<=len(en.split())<=60 and 8<=len(zh)<=200) or not re.search(r"[\u3400-\u9fff]",zh):
            continue
        if a in en_seen or b in zh_seen:continue
        en_seen.add(a);zh_seen.add(b)
        usable.append((i,en,zh))
    items=random.Random(3701).sample(usable,CANDIDATES)
    ix=random.Random(4701).sample(range(CANDIDATES),QUERIES)
    return items,ix


class Encoder:
    def __init__(self,name):
        self.name=name
        self.path=Path("models")/name
        self.tok=AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side="left" if name.startswith("Qwen") else "right"
        self.model=AutoModel.from_pretrained(self.path,dtype=torch.bfloat16).eval().cuda()

    @torch.inference_mode()
    def encode(self, texts, query):
        if self.name.startswith("Qwen"):
            hint="Instruct: Given a translation memory query, retrieve the matching passage in the other language.\nQuery: "
            prefix=hint if query else ""
        else:prefix="query: " if query else "passage: "
        out=[]
        for i in range(0,len(texts),12):
            batch=self.tok([prefix+s for s in texts[i:i+12]],return_tensors="pt",padding=True,
                           truncation=True,max_length=256).to("cuda")
            h=self.model(**batch).last_hidden_state.float()
            mask=batch.attention_mask
            pooled=h[:,-1] if self.name.startswith("Qwen") else (h*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
            out.append(torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(out)


def order(scores):
    return np.argsort(-scores,axis=1,kind="stable")


def rrf(dense,lexical):
    combined = 1 / (61 + np.argsort(order(dense), axis=1))
    for i, row in enumerate(lexical):
        positive = np.flatnonzero(row > 0)
        for score in np.unique(row[positive]):
            tied = positive[row[positive] == score]
            midrank = 1 + np.count_nonzero(row > score) + (len(tied)-1)/2
            combined[i, tied] += 1 / (60 + midrank)
    return combined


def evaluate(scores,targets,items, require_overlap=False):
    results=[]
    for row,(ranked,target) in enumerate(zip(order(scores),targets)):
        if require_overlap:
            ranked = ranked[scores[row,ranked] > 0]
        indices = np.flatnonzero(ranked == target)
        rank = int(indices[0])+1 if len(indices) else None
        results.append({"query_row":items[target][0],"rank":rank,"top3":[items[i][0] for i in ranked[:3]]})
    ranks=np.array([x["rank"] if x["rank"] is not None else np.inf for x in results])
    return {"top1":int((ranks==1).sum()),"top10":int((ranks<=10).sum()),
            "ndcg10":float(np.mean(np.where(ranks<=10,1/np.log2(1+ranks),0))),"rows":results}


def version_test(enc):
    # All three metadata records have the same source. An embedding cannot identify the approved version.
    devices=["MX-72","MX-27","XR-18","XR-81"]
    parts=["protective cover","torque sensor","service panel","drive module"]
    docs=[{"tenant":t,"rev":v,"device":dev,"source":f"{dev} {p}: approved component terminology.",
           "target":f"{t}/{v}/{dev}/{p}"} for dev in devices for p in parts
          for t,v in [("B",2),("A",1),("A",2)]]
    tests=[(t,v,dev,p) for dev in devices for p in parts for t,v in [("A",1),("A",2),("B",2)]]
    queries=[f"{dev} {p}" for _,_,dev,p in tests]
    scores=enc.encode(queries,True) @ enc.encode([d["source"] for d in docs],False).T
    results=[]
    for (t,v,dev,p),s in zip(tests,scores):
        raw=int(np.argmax(s))
        allowed=np.array([d["tenant"]==t and d["rev"]==v for d in docs])
        scoped=int(np.argmax(np.where(allowed,s,-np.inf)))
        gold=f"{t}/{v}/{dev}/{p}"
        results.append({"query":gold,"unfiltered":docs[raw]["target"],"scoped":docs[scoped]["target"]})
    return {"n":len(results),"unfiltered_exact":sum(x["query"]==x["unfiltered"] for x in results),
            "scoped_exact":sum(x["query"]==x["scoped"] for x in results),"rows":results}


def main():
    items,ix=retrieve_pairs()
    data={"corpus_sha256":hashlib.sha256(Path("correct_translations.json").read_bytes()).hexdigest(),
          "candidate_ids":[x[0] for x in items],"query_ids":[items[i][0] for i in ix],"directions":{},"revisions":{}}
    lexical={}
    for direction,src,tgt in [("en_to_zh",1,2),("zh_to_en",2,1)]:
        scores=bm25([items[i][src] for i in ix],[x[tgt] for x in items])
        lexical[direction]=scores
        data["directions"][direction]={"bm25":evaluate(scores,ix,items,require_overlap=True)}
    for name in MODELS:
        enc=Encoder(name)
        data["revisions"][name]=(enc.path/"source_revision").read_text().strip()
        for direction,src,tgt in [("en_to_zh",1,2),("zh_to_en",2,1)]:
            scores=enc.encode([items[i][src] for i in ix],True) @ enc.encode([x[tgt] for x in items],False).T
            data["directions"][direction][name]=evaluate(scores,ix,items)
            data["directions"][direction][name+"+bm25"]=evaluate(rrf(scores,lexical[direction]),ix,items)
        if name.startswith("Qwen"):data["tenant_version_fixture"]=version_test(enc)
        del enc
        torch.cuda.empty_cache()
    Path("retrieval.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
