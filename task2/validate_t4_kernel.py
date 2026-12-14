"""Check patched GQA prefix attention against explicit FP32 causal attention."""
from __future__ import annotations

from pathlib import Path
import math

from .common import read_json, write_json
from .environment import capture


def main():
    import torch
    from vllm.attention.ops.prefix_prefill import context_attention_fwd
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    device, dtype = "cuda", torch.float16
    heads, kv_heads, dim, block = 28, 4, 128, 16
    query_lengths, contexts = [1, 5, 33, 129], [0, 240, 64, 257]
    max_blocks = math.ceil(max(contexts)/block)
    blocks = len(contexts)*max_blocks
    table = torch.randperm(blocks,device=device).reshape(len(contexts),max_blocks)
    kc = torch.zeros((blocks,block,kv_heads,dim),dtype=dtype,device=device)
    vc = torch.zeros_like(kc)
    qs, ks, vs, refs = [], [], [], []
    with torch.inference_mode():
        for index,(length,prefix) in enumerate(zip(query_lengths,contexts)):
            q = torch.randn((length,heads,dim),device=device,dtype=dtype)*.1
            k = torch.randn((prefix+length,kv_heads,dim),device=device,dtype=dtype)*.1
            v = torch.randn_like(k)*.1
            for token in range(prefix):
                physical = table[index,token//block]
                kc[physical,token%block] = k[token]
                vc[physical,token%block] = v[token]
            qs.append(q); ks.append(k[prefix:]); vs.append(v[prefix:])
            key = k.repeat_interleave(heads//kv_heads,dim=1).transpose(0,1).float()
            val = v.repeat_interleave(heads//kv_heads,dim=1).transpose(0,1).float()
            logits = q.transpose(0,1).float() @ key.transpose(1,2) / math.sqrt(dim)
            mask = torch.arange(prefix+length,device=device)[None,:] <= prefix+torch.arange(length,device=device)[:,None]
            logits.masked_fill_(~mask,float("-inf"))
            refs.append((logits.softmax(-1) @ val).transpose(0,1).to(dtype))
        query, key, value, reference = (torch.cat(x,dim=0) for x in (qs,ks,vs,refs))
        key_cache = kc.reshape(blocks,block,kv_heads,dim//8,8).permute(0,2,3,1,4).contiguous()
        value_cache = vc.permute(0,2,3,1).contiguous()
        starts = torch.tensor([0]+query_lengths,device=device,dtype=torch.long).cumsum(0)
        seqs = torch.tensor([q+c for q,c in zip(query_lengths,contexts)],device=device,dtype=torch.long)
        output = torch.empty_like(query)
        scale = torch.tensor(1.,device=device)
        context_attention_fwd(query,key,value,output,"auto",key_cache,value_cache,table,starts,seqs,
                              max(contexts),max(query_lengths),scale,scale)
        torch.cuda.synchronize()
        torch.testing.assert_close(output,reference,atol=3e-4,rtol=1e-3)
        error = float((output.float()-reference.float()).abs().max().item())
    patch = read_json(Path("outputs/t4-tile-patch.json"))
    info = capture()
    if patch["patched_sha256"] != info["vllm_source_sha256"]["attention/ops/prefix_prefill.py"]:
        raise RuntimeError("Kernel validation and patch identity differ")
    result = {"passed":True,"reference":"Explicit FP32 scaled dot-product + bottom-right causal mask + softmax; cast to FP16",
              "query_lengths":query_lengths,"prefix_lengths":contexts,"heads":heads,"kv_heads":kv_heads,"head_dim":dim,
              "block_size":block,"cache_layout":"Paged, noncontiguous physical block table; FP16",
              "max_absolute_error":error,"atol":3e-4,"rtol":1e-3,"patch_sha256":patch["patched_sha256"]}
    write_json(Path("outputs/t4-kernel-validation.json"),result)
    print(result)


if __name__ == "__main__":
    main()
