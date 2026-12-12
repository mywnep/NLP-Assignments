"""Replay the class scenarios with real components on explicitly reconstructed DOCX files."""

import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED","False")
from docx import Document
from docling.document_converter import DocumentConverter
from haystack import Pipeline, component
from qdrant_client import QdrantClient, models

from replay import A1, DOCS, evaluate, replay

TEXTS={
    "S-LW-819":"维修工单。核验事故、设备、故障、保修状态与两项金额。",
    A1:"合同补充协议。岚湾 MX-72 过保 M2 故障的零件费承担按生效日期核验。",
    "W-LW-v2":"附件修订。合同签署日和生效日决定过渡期间适用的版本。",
    "W-LW-v1":"基准附件。维修执行方、零件费及现场工时费承担。",
    "C-240":"维修合同，核验签署日期、生效日期及适用附件。",
    "P-MX72-r3":"故障分类手册。用故障码查设备的故障类别。",
    "FAQ-MX72-11":"常见问题。过去的维修答复记录供查阅。",
    "REG-C240":"合同目录。检查核验日期可见的正式补充协议。",
    "A1-DRAFT":"修订草案。尚待签署的费用条款。",
    "OTHER-REGION":"外区附件。其他区域的维修条款。",
}
QUERY="岚湾合同 C-240 与 MX-72 故障 F17 的维修，零件费、现场工时费和执行方按哪些证据核验？"


def tokens(s):
    return re.findall(r"[A-Z0-9]+|[\u3400-\u9fff]",s.upper())


def parse(directory):
    converter=DocumentConverter()
    documents={}
    for i,(key,fields) in enumerate(DOCS.items()):
        d=Document()
        d.add_heading(key,0)
        d.add_paragraph(TEXTS[key])
        table=d.add_table(rows=0,cols=2)
        for label,val in [("field","value"),*fields.items()]:
            if label in {"rank","score"}:continue
            a,b=table.add_row().cells
            a.text=label
            b.text=val if label=="field" else json.dumps(val,ensure_ascii=False)
        path=directory/f"doc{i}.docx"
        d.save(path)
        parsed=converter.convert(path).document
        grid=parsed.tables[0].data.grid
        payload={row[0].text:json.loads(row[1].text) for row in grid[1:]}
        assert payload=={k:v for k,v in fields.items() if k not in {"rank","score"}}
        body=" ".join(t.text for t in parsed.texts)
        assert key in body and TEXTS[key] in body
        documents[key]={"text":body,"payload":payload,"table_fields":list(payload)}
    return documents


def vector(text,vocab):
    counts=Counter(tokens(text))
    norm=math.sqrt(sum(counts[w]**2 for w in vocab)) or 1
    return [counts[w]/norm for w in vocab]


@component
class Search:
    def __init__(self,docs):
        self.vocab=sorted({w for d in docs.values() for w in tokens(d["text"])}|set(tokens(QUERY)))
        self.client=QdrantClient(":memory:")
        self.client.create_collection("clauses",vectors_config=models.VectorParams(
            size=len(self.vocab),distance=models.Distance.DOT))
        points=[]
        for i,(key,doc) in enumerate(docs.items()):
            p=doc["payload"]
            points.append(models.PointStruct(id=i,vector=vector(doc["text"],self.vocab),payload={
                "doc_id":key,"region":p["region"],"kind":p["kind"],"role":p["role"],
                "known":int(p["known"].replace("-","")),"fields":p}))
        self.client.upsert("clauses",points=points)

    @component.output_types(candidates=list)
    def run(self,request:dict):
        def one(key,val):
            return models.FieldCondition(key=key,match=models.MatchValue(value=val))
        def among(key,options):
            return models.FieldCondition(key=key,match=models.MatchAny(any=options))
        filters=models.Filter(must=[one("region","LW"),among("kind",["formal","reference"]),
            among("role",["both",request["role"]]),models.FieldCondition(key="known",
                range=models.Range(lte=int(request["cutoff"].replace("-",""))))],
            must_not=[one("doc_id",A1)] if request.get("exclude_a1") else [])
        hits=self.client.query_points("clauses",query=vector(QUERY,self.vocab),query_filter=filters,
                                     with_payload=True,limit=8).points
        return {"candidates":[{"key":x.payload["doc_id"],"score":x.score,"fields":x.payload["fields"]} for x in hits]}


@component
class Assemble:
    @component.output_types(evidence=dict,dropped=dict)
    def run(self,candidates:list,request:dict):
        pack,dropped={},{}
        for c in candidates:
            key,p=c["key"],dict(c["fields"])
            if p["kind"]!="formal":dropped[key]="reference_only"
            elif key==A1 and request.get("drop_a1"):dropped[key]="assembly_drop"
            else:
                if key=="S-LW-819":p["event"]=request["event"]
                pack[key]=p
        return {"evidence":pack,"dropped":dropped}


@component
class Review:
    @component.output_types(answer=dict)
    def run(self,evidence:dict,request:dict):
        return {"answer":evaluate(evidence,request["role"],request.get("all_fees",False))}


def main():
    with tempfile.TemporaryDirectory() as temp:
        docs=parse(Path(temp))
    pipe=Pipeline()
    pipe.add_component("search",Search(docs))
    pipe.add_component("pack",Assemble())
    pipe.add_component("review",Review())
    pipe.connect("search.candidates","pack.candidates")
    pipe.connect("pack.evidence","review.evidence")
    variants={"normal":{},"retrieval_fault":{"exclude_a1":True},"assembly_fault":{"drop_a1":True},
              "historical":{"cutoff":"2026-08-21"},"frontline":{"role":"frontline"},
              "before_effective":{"event":"2026-08-14"},"on_effective":{"event":"2026-08-15"},
              "reader_fault":{"all_fees":True}}
    runs={}
    for name,kw in variants.items():
        req={"cutoff":"2026-08-24","role":"reviewer","event":"2026-08-20",**kw}
        result=pipe.run({c:{"request":req} for c in ("search","pack","review")},
                        include_outputs_from={"search","pack","review"})
        original=replay(**kw)
        assert {c["key"] for c in result["search"]["candidates"]}==set(original["candidates"])
        assert set(result["pack"]["evidence"])==set(original["evidence"]) and result["review"]["answer"]==original["answer"]
        runs[name]={"request":req,**result}
    Path("contract.json").write_text(json.dumps({"scope":"ten reconstructed DOCX files; lexical dot-product rankings computed from parsed text",
        "packages":{"docling-slim":"2.148.0","qdrant-client":"1.20.0","haystack-ai":"3.4.1"},
        "query":QUERY,"parsed_documents":docs,"runs":runs},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
