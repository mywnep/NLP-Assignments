"""Retrieve guideline section identifiers for a fixed set of navigation questions."""

import json
import re
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

# Section summaries in Chinese, for evidence navigation only. Gold labels are defined
# by the exercise authors from the NICE contents, with no patient or treatment labels.
SECTIONS={
    "NG133:1.2":"妊娠期高血压疾病中如何评估蛋白尿",
    "NG133:1.3":"孕前已有慢性高血压的孕妇管理",
    "NG133:1.4":"妊娠后发生高血压的评估和管理",
    "NG133:1.5":"发生子痫前期时的孕产管理",
    "NG133:1.6":"孕期高血压疾病中的胎儿监测",
    "NG136:1.1":"成人血压测量方法、设备使用及体位变化",
    "NG136:1.2":"成人高血压诊断，包括动态及家庭血压",
    "NG136:1.3":"高血压成人的心血管风险与靶器官损害评估",
    "NG203:1.1":"慢性肾病的检查，肾小球滤过率与蛋白尿等检查",
    "NG203:1.2":"按肾功能与白蛋白尿对慢性肾病进行分级",
    "NG203:1.3":"慢性肾病随访频率及进展监测",
}
QUESTIONS=[
    ("孕妇血压升高时，尿蛋白化验的章节在哪？",["NG133:1.2"]),
    ("孕期高血压时查看胎儿状况应查哪一节？",["NG133:1.6"]),
    ("成人如何在家里测量来确认高血压诊断？",["NG136:1.2"]),
    ("高血压患者的靶器官损害评估在哪？",["NG136:1.3"]),
    ("慢性肾病如何分期分级？",["NG203:1.2"]),
    ("到哪找慢性肾病复查间隔？",["NG203:1.3"]),
    ("查孕期尿蛋白评估，同时找胎儿监护章节。",["NG133:1.2","NG133:1.6"]),
    ("想核对慢性肾病分级，另外找复查频率。",["NG203:1.2","NG203:1.3"]),
    ("成人的血压测量方法，同时查已患高血压者的靶器官评估。",["NG136:1.1","NG136:1.3"]),
    ("查孕前已有高血压的孕妇管理，另外找慢性肾病的检查。",["NG133:1.3","NG203:1.1"]),
    ("孕妇高血压胎儿监护及慢性肾病复查间隔分别在哪？",["NG133:1.6","NG203:1.3"]),
    ("需要妊娠高血压管理和成人血压家庭诊断两处资料。",["NG133:1.4","NG136:1.2"]),
]


@torch.inference_mode()
def main():
    path=Path("models/multilingual-e5-small")
    tok=AutoTokenizer.from_pretrained(path)
    model=AutoModel.from_pretrained(path,dtype=torch.bfloat16).eval().cuda()
    def encode(texts):
        b=tok(texts,return_tensors="pt",padding=True).to("cuda")
        h=model(**b).last_hidden_state.float()
        return torch.nn.functional.normalize((h*b.attention_mask[:,:,None]).sum(1)/b.attention_mask.sum(1)[:,None])
    ids=list(SECTIONS)
    corpus=encode(["passage: "+SECTIONS[k] for k in ids])
    def ranking(q):
        return [ids[i] for i in (encode(["query: "+q])@corpus.T)[0].argsort(descending=True).tolist()]
    rows=[]
    for q,gold in QUESTIONS:
        whole=ranking(q)[:2]
        parts=re.split(r"[，,]\s*(?:同时|另外)",q,maxsplit=1)
        chosen=whole
        if len(parts)>1:
            ranked=[ranking(s) for s in parts]
            first=ranked[0][0]
            chosen=[first,next(i for i in ranked[1] if i!=first)]
        rows.append({"question":q,"gold":gold,"single":whole,"routed":chosen,"subqueries":parts,
                     "single_complete":set(gold)<=set(whole),"routed_complete":set(gold)<=set(chosen)})
    result={"index":SECTIONS,"sources":{k:"https://www.nice.org.uk/guidance/"+k.lower()+"/chapter/recommendations"
            for k in ("NG133","NG136","NG203")},"scope":"manual section-navigation labels, two returned sections per arm",
            "model":path.name,"revision":(path/"source_revision").read_text().strip(),"rows":rows}
    Path("guidelines.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
