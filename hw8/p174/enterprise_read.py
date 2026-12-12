"""Compare whole authorized packet, top fragments, and reading their parent documents."""

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer


PARTS=[("MX-72","guard","防护盖","保护罩","隔离盖"),("MX-27","guard","防尘盖","护盖","护板"),
       ("ZT-40","spring","回位簧","复位弹簧","压簧"),("ZT-04","spring","张紧簧","预紧弹簧","止动簧")]


def documents():
    docs=[]
    for model,word,old,cur,b in PARTS:
        for tenant,rev,term in [("甲",1,old),("甲",2,cur),("乙",1,b)]:
            title=f"{tenant}项目 {model} 术语审批记录 v{rev}"
            # Definitions and their typical abbreviations can span two chunks.
            chunks=[f"{title}。英文名称 {word}。本项中文定稿见本文件译审附注。",
                    f"译审附注：在本项目的适用版本中，唯一批准的中文译名为“{term}”。"]
            docs.append({"id":f"{tenant}/{model}/v{rev}","tenant":tenant,"rev":rev,"model":model,
                         "cutoff":202401 if rev==1 else 202501,"chunks":chunks,"term":term})
    return docs


def lex(text):
    return set(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]",text.lower()))


@torch.inference_mode()
def main():
    docs=documents()
    path=Path("models/Qwen2.5-0.5B-Instruct")
    t=AutoTokenizer.from_pretrained(path)
    m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16).eval().cuda()
    logs=[]
    for model,word,*_ in PARTS:
        for tenant,date in [("甲",202406),("甲",202506),("乙",202506)]:
            permitted=[d for d in docs if d["tenant"]==tenant and d["cutoff"]<=date]
            latest={d["model"]:max(x["rev"] for x in permitted if x["model"]==d["model"]) for d in permitted}
            current=[d for d in permitted if d["rev"]==latest[d["model"]]]
            target=next(d for d in current if d["model"]==model)
            q=f"{tenant}项目的 {model} 设备，英文名称 {word} 在该版本批准的中文译名是什么？"
            pool=[(d["id"],i,s) for d in current for i,s in enumerate(d["chunks"])]
            near=sorted(pool,key=lambda r:-len(lex(q)&lex(r[2])))[:2]
            parents={r[0] for r in near}
            rows={}
            for arm,context in [("whole",pool),("fragments",near),
                                ("expanded",[r for r in pool if r[0] in parents])]:
                rendered="\n".join(f"[{rid} §{i+1}] {s}" for rid,i,s in context)
                msgs=[{"role":"system","content":"根据所给术语资料作答。有依据就只给一个中文译名，缺少依据写“缺证”。"},
                      {"role":"user","content":rendered+"\n\n"+q}]
                text=t.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
                ids=t(text,return_tensors="pt").to("cuda")
                out=m.generate(**ids,do_sample=False,max_new_tokens=24,pad_token_id=t.eos_token_id)
                reply=t.decode(out[0,ids.input_ids.shape[1]:],skip_special_tokens=True).strip()
                rows[arm]={"evidence":[[r[0],r[1]+1] for r in context],
                           "contains_evidence":any(r[0]==target["id"] and r[1]==1 for r in context),
                           "reply":reply,"exact":reply.strip(" 。“”\"'")==target["term"],
                           "input_tokens":ids.input_ids.shape[1]}
            logs.append({"query":q,"as_of":date,"gold_source":target["id"],"gold":target["term"],"arms":rows})
    Path("enterprise.json").write_text(json.dumps({"scope":"synthetic authorized translation-memory packets",
        "documents":docs,"model":path.name,"revision":(path/"source_revision").read_text().strip(),
        "trials":logs},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
