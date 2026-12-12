"""Train one full Mamba-3 MIMO or RWKV-7 mixer on the same key-update sequences."""

import argparse
import ast
import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange, repeat
from torch import nn
from torch.nn import functional as F
from fla.layers import mamba3, rwkv7

REF_URL = ("https://raw.githubusercontent.com/state-spaces/mamba/"
           "e9594ce1c732d97440f0332fdc43170a2294dbfa/tests/ops/tilelang/test_mamba3_mimo.py")
REF_SHA = "2259f1f32b4c58ef3ed2976076bd4ab6a50382a9902a16fbfbac404a1fde3618"
STEPS, BATCH = 500, 64


@dataclass(frozen=True)
class Layout:
    hidden: int
    mamba_state: int
    mamba_head: int
    paths: int
    rwkv_head: int

    def buffers(self):
        heads = self.hidden // self.mamba_head
        mamba = {"matrix":self.hidden*self.mamba_state,
                 "previous_keys":heads*self.paths*self.mamba_state,
                 "previous_values":self.hidden*self.paths, "angles":heads*(self.mamba_state//2)}
        rwkv = {"matrix":self.hidden*self.rwkv_head, "previous_hidden":self.hidden}
        assert sum(mamba.values()) == sum(rwkv.values())
        return mamba, rwkv


def install_reference(layout, ablate=False):
    nbytes = 4 * sum(layout.buffers()[0].values())
    # Use the upstream differentiable PyTorch recurrence; only evaluate the pinned function.
    path = Path("mamba_reference_test.py")
    source = path.read_bytes() if path.exists() else urllib.request.urlopen(REF_URL,timeout=30).read()
    if hashlib.sha256(source).hexdigest() != REF_SHA:
        raise ValueError("Mamba-3 reference SHA-256 mismatch")
    func = next(f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef) and f.name=="mamba3_MIMO_step_ref")
    import typing
    ns = dict(torch=torch,math=math,F=F,repeat=repeat,rearrange=rearrange,Optional=typing.Optional,Tuple=typing.Tuple)
    exec(compile(ast.Module(body=[func],type_ignores=[]), "upstream_mamba3_reference", "exec"),ns)
    def apply(**kw):
        for name in ("chunk_size","rotary_dim_divisor","dtype","cu_seqlens"):
            kw.pop(name)
        state=kw.pop("return_state")
        kw["MIMO_O"]=kw.pop("MIMO_Out")
        if ablate:
            # Leave readheads, values and the direct path unchanged; only the first path writes.
            kw["K"] = kw["K"].clone()
            kw["K"][:,:,1:] = 0
            kw["K_bias"] = kw["K_bias"].clone()
            kw["K_bias"][:,1:] = 0
        result, buffers=ns["mamba3_MIMO_step_ref"](**kw)
        assert sum(t[0].numel()*t.element_size() for t in buffers)==nbytes
        return (result,*buffers) if state else result
    mamba3.mamba3_mimo_combined=apply

    # BlinkDL x070 recurrence, in the key-by-value orientation used by FLA.
    def scan(r,w,k,v,a,b,**kw):
        assert kw.get("initial_state") is None and kw.get("cu_seqlens") is None
        state = k.new_zeros(k.shape[0],k.shape[2],k.shape[3],v.shape[3])
        out = []
        for t in range(k.shape[1]):
            old = (a[:,t,:,None,:] @ state)
            correction = 0 if ablate else b[:,t,:,:,None]*old
            state = w[:,t].exp().unsqueeze(-1)*state + correction + k[:,t,:,:,None]*v[:,t,:,None,:]
            out.append((r[:,t,:,None,:] @ state).squeeze(-2))
        assert state[0].numel()*state.element_size()+layout.hidden*4==nbytes
        return torch.stack(out,1),state if kw.get("output_final_state") else None
    rwkv7.chunk_rwkv7=scan
    rwkv7.fused_mul_recurrent_rwkv7=lambda r,w,k,v,kk,a,**kw: scan(r,w,k,v,-kk,kk*a,**kw)


def data(gen,n):
    # Six events plus a query. Five distinct initial keys, then one new or overwritten key.
    keys=torch.rand(n,24,generator=gen).argsort(1)[:,:6].clone()
    vals=torch.randint(8,(n,6),generator=gen)
    mode=torch.randint(3,(n,),generator=gen)
    old=torch.randint(5,(n,),generator=gen)
    other=(old+torch.randint(1,5,(n,),generator=gen))%5
    ar=torch.arange(n)
    keys[:,5]=torch.where(mode==0,keys[:,5],keys[ar,old])
    vals[:,5]=(vals[ar,old]+torch.randint(1,8,(n,),generator=gen))%8
    target=torch.where(mode==2,other,5)
    q=keys[ar,target]
    return (torch.cat((keys,q[:,None]),1).cuda(),F.pad(vals,(0,1),value=8).cuda(),
            vals[ar,target].cuda(),mode.cuda())


class Model(nn.Module):
    def __init__(self,name,layout):
        super().__init__()
        self.keys=nn.Embedding(24,layout.hidden)
        self.values=nn.Embedding(9,layout.hidden)
        self.norm=nn.LayerNorm(layout.hidden)
        self.head=nn.Linear(layout.hidden,8)
        if name=="mamba3":
            self.cell=mamba3.Mamba3(hidden_size=layout.hidden,state_size=layout.mamba_state,
                expand=1,head_dim=layout.mamba_head,rope_fraction=1.0,is_mimo=True,mimo_rank=layout.paths,layer_idx=0)
        else:
            self.cell=rwkv7.RWKV7Attention(hidden_size=layout.hidden,head_dim=layout.rwkv_head,
                                          layer_idx=0,num_hidden_layers=2)

    def forward(self,k,v):
        x=self.keys(k)+self.values(v)
        out=self.cell(x)[0]
        return self.head(self.norm(x[:,-1]+out[:,-1]))


@torch.no_grad()
def scores(model, inputs, gold, task):
    predict = torch.cat([model(k,v).argmax(-1) for k,v in zip(inputs[0].split(128),inputs[1].split(128))])
    metrics = {}
    for i,name in enumerate(("new","overwrite","untouched")):
        mask = task == i
        metrics[name] = {"correct":((predict==gold)&mask).sum().item(),"n":mask.sum().item()}
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-two-path", action="store_true", help="Reproduce the smaller two-path layout.")
    pilot = parser.parse_args().pilot_two_path
    layout = Layout(80,12,10,2,16) if pilot else Layout(160,20,10,4,32)
    mamba_buffers, rwkv_buffers = layout.buffers()
    torch.set_num_threads(1)
    test=data(torch.Generator().manual_seed(743),2048)
    # Keep all original events, query and label. Insert two new, unrelated writes before querying.
    rng = torch.Generator().manual_seed(746)
    used = F.one_hot(test[0][:,:-1].cpu(),24).sum(1).bool()
    filler_keys = torch.rand(used.shape,generator=rng).masked_fill(used,2).argsort(1)[:,:2].cuda()
    filler_values = torch.randint(8,(len(used),2),generator=rng).cuda()
    delayed = (torch.cat((test[0][:,:-1],filler_keys,test[0][:,-1:]),1),
               torch.cat((test[1][:,:-1],filler_values,test[1][:,-1:]),1))
    records=[]
    for seed in [13,29,47]:
        for name in ["mamba3","rwkv7"]:
            install_reference(layout)
            torch.manual_seed(seed)
            model=Model(name,layout).cuda()
            training=torch.Generator().manual_seed(7300+seed)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for _ in range(STEPS):
                k,v,y,_=data(training,BATCH)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(k,v),y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            assert torch.isfinite(loss)
            model.eval()
            metrics=scores(model,test,test[2],test[3])
            record={"seed":seed,"model":name,"parameters":sum(p.numel() for p in model.parameters()),
                    "state_bytes_per_sequence":4*sum(mamba_buffers.values()),"test":metrics,
                    "two_intervening_writes":scores(model,delayed,test[2],test[3])}
            if not pilot:
                install_reference(layout,ablate=True)
                record["ablation"]="one_write_path" if name=="mamba3" else "remove_directed_subtraction"
                record["ablated_immediate"]=scores(model,test,test[2],test[3])
                record["ablated_two_writes"]=scores(model,delayed,test[2],test[3])
            records.append(record)
            print(seed,name,metrics,flush=True)
    path=Path("states.json" if pilot else "four_path.json")
    path.write_text(json.dumps({"implementation":"fla 0.6.1 mixers, pinned Mamba-3 reference scan, RWKV x070 recurrence",
        "mamba_reference":REF_URL,"rwkv_reference":"https://github.com/BlinkDL/RWKV-LM/blob/2eebb381a6160837ac45896c60d6963ef3cda929/RWKV-v7/rwkv_v7_demo_rnn.py",
        "mimo_paths":layout.paths,"mamba_state_floats":mamba_buffers,
        "rwkv_state_floats":rwkv_buffers,"state_dtype":"float32",
        "steps":STEPS,"batch":BATCH,"tokens_per_sample":7,"runs":records},indent=2)+"\n")


if __name__=="__main__":
    main()
