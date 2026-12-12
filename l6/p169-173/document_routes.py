"""Compare row-aware OCR with direct image-to-JSON on the class packet and frozen variants."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rapidocr_onnxruntime import RapidOCR
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

FEES=["零件费","现场工时费"]
DOC_FIELDS=["基础合同编号","设备编号","生效日期"]
SOURCES=["c6d785d53bb905eb2b7bb1026c99fd7aedda5513f47a0f83d4f7fc81a46badb4",
         "9dcd49b577acfd418d40861fb1f6adaa966dd2b2226b76450e5363cd5be0a96f"]
TASKS={"contract":"请从补充协议里抽取基础合同编号、设备编号、生效日期。请勿混用签署日。",
       "fees":"请从费用表读取零件费和现场工时费两行的确认金额（元），写整数。空格记作 null。"}


def cases():
    files=[Path("l6-p170.png"),Path("l6-p171.png")]
    assert [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]==SOURCES
    a,b=[Image.open(f).convert("RGB") for f in files]
    gold={"基础合同编号":"C-240","设备编号":"MX-72","生效日期":"2026-08-15"}
    yield "agreement","contract",a,gold
    base={FEES[0]:4800,FEES[1]:1200}
    yield "order","fees",b,base
    rectangles=[(710,448,832,504),(710,538,832,594)]
    swapped=b.copy()
    for i in range(2):
        swapped.paste(b.crop(rectangles[1-i]),rectangles[i])
    yield "swapped_pixels","fees",swapped,{FEES[0]:1200,FEES[1]:4800}
    empty=b.copy()
    ImageDraw.Draw(empty).rectangle(rectangles[1],fill=b.getpixel((715,544)))
    yield "empty_cell","fees",empty,{FEES[0]:4800,FEES[1]:None}
    yield "blurred_order","fees",b.filter(ImageFilter.GaussianBlur(2)),base
    font=ImageFont.truetype("NotoSansCJKsc-Regular.otf",30)
    for i,values in enumerate([(2860,730),(810,None),(1240,930),(None,540)]):
        canvas=Image.new("RGB",(900,590),"white")
        draw=ImageDraw.Draw(canvas)
        draw.text((45,32),"维修费用核验单",font=font,fill="black")
        draw.text((52,120),"费用项目",font=font,fill="black")
        draw.text((525,120),"确认金额（元）",font=font,fill="black")
        labels=FEES if i%2==0 else FEES[::-1]
        for j,label in enumerate(labels):
            y=215+110*j
            draw.line((40,y-20,850,y-20),fill="gray",width=2)
            draw.text((57,y),label,font=font,fill="black")
            val=values[FEES.index(label)]
            if val is not None:draw.text((550,y+2),str(val),font=font,fill="black")
        yield f"new_layout_{i}","fees",canvas,dict(zip(FEES,values))


def read_ocr(engine,image,task):
    raw,_=engine(np.asarray(image))
    boxes=[{"text":text,"box":[round(min(p[0] for p in quad)),round(min(p[1] for p in quad)),
                              round(max(p[0] for p in quad)),round(max(p[1] for p in quad))]}
           for quad,text,_ in raw or []]
    if task=="contract":
        def first(pattern,subset):
            for item in subset:
                match=re.search(pattern,item["text"].upper().replace(" ",""))
                if match:return match[0]
        # The supplement number in the title starts with the base identifier.
        # Only a complete identifier can support the base-contract field.
        base_id = r"(?<![A-Z0-9－-])C[-－]\d{3}(?![A-Z0-9－-])"
        values={DOC_FIELDS[0]:first(base_id,boxes),DOC_FIELDS[1]:first(r"MX[-－]\d+",boxes),
                DOC_FIELDS[2]:first(r"\d{4}-\d{2}-\d{2}",[b for b in boxes if "生效" in b["text"]])}
    else:
        values={}
        for field in FEES:
            matches=[b["box"] for b in boxes if field==b["text"].strip() and b["box"][0]<image.width/2]
            if len(matches)!=1:continue
            top,bottom=matches[0][1::2]
            numbers=[b["text"] for b in boxes if re.fullmatch(r"\d+",b["text"]) and b["box"][0]>image.width/2
                     and min(bottom,b["box"][3])>max(top,b["box"][1])]
            if len(numbers)<=1:values[field]=int(numbers[0]) if numbers else None
    return values,boxes


@torch.inference_mode()
def main():
    path=Path("models/Qwen2.5-VL-3B-Instruct")
    proc=AutoProcessor.from_pretrained(path,min_pixels=256*28*28,max_pixels=1024*28*28)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,dtype=torch.bfloat16,
               attn_implementation="sdpa").eval().cuda()
    engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
    out=[]
    for name,task,img,gold in cases():
        fields,boxes=read_ocr(engine,img,task)
        prompt=TASKS[task]+"只输出一个 JSON 对象，字段名依次为"+"、".join(gold)+"。"
        text=proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}],
                                      tokenize=False,add_generation_prompt=True)
        data=proc(text=[text],images=[img],return_tensors="pt").to("cuda")
        ids=model.generate(**data,do_sample=False,max_new_tokens=120)
        reply=proc.batch_decode(ids[:,data.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
        try:
            result=json.loads(re.search(r"\{.*?\}",reply,re.S)[0])
        except (TypeError,ValueError):result={}
        def grade(pred):
            return {field: field in pred and (pred[field]==val or
                (type(val) is int and str(pred[field])==str(val))) for field,val in gold.items()}
        out.append({"id":name,"task":task,"pixels_sha256":hashlib.sha256(img.tobytes()).hexdigest(),
                    "gold":gold,"ocr_fields":fields,"ocr_boxes":boxes,"ocr_checks":grade(fields),
                    "vlm_reply":reply,"vlm_fields":result,"vlm_checks":grade(result),"prompt":prompt})
        print(name,out[-1]["ocr_checks"],out[-1]["vlm_checks"],flush=True)
    Path("document.json").write_text(json.dumps({"base_sha256":SOURCES,"model":path.name,
        "revision":(path/"source_revision").read_text().strip(),"cases":out},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
