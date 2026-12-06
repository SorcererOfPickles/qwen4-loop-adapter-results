"""
用通用桥生成干净的 token 级 ΔV 数据（判官的训练信号）。

pass1 = LoRA（不带桥）
pass2 = LoRA + 通用桥
ΔV = CE1 - CE2   （逐 token）

三领域语料，按文件隔离：训练文件用于训判官，留出文件用于验判官。
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402
from train_general import code_texts, math_texts, prose_texts, to_chunks  # noqa: E402
from train_judge3 import feats  # noqa: E402

CORE, HIDDEN, NS = 12, 2048, 4
R = 32


class EntryBridge(nn.Module):
    def __init__(self, ns=NS, dm=HIDDEN, r=R):
        super().__init__()
        self.ns, self.dm = ns, dm
        self.down = nn.Parameter(torch.randn(ns, dm, r) / math.sqrt(dm))
        self.up = nn.Parameter(torch.zeros(ns, r, dm))
        self.step = nn.Parameter(torch.zeros(1, 1, ns, dm))

    def forward(self, h12, h27):
        tgt = h12.device
        a, b = h12.to(self.down.device), h27.to(self.down.device)
        B, T, _ = a.shape
        s12 = a.view(B, T, self.ns, self.dm).float()
        s27 = b.view(B, T, self.ns, self.dm).float()
        z = torch.einsum("btsd,sdr->btsr", s27 - s12, self.down)
        out = s12 + torch.einsum("btsr,srd->btsd", z, self.up) + self.step
        return out.reshape(B, T, -1).to(tgt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--per-domain", type=int, default=100, dest="per_domain")
    ap.add_argument("--bridge", type=str, default=r"C:\AI\qwen4-loop-adapter\bridge_general.pt")
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()

    model, tok = build(args)
    for p in model.parameters():
        p.requires_grad_(False)
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    set_peft_model_state_dict(model, load_file(r"C:\AI\qwen4-loop-adapter\lora_pass2b\adapter_model.safetensors"))
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.get_base_model().model.language_model

    bridge = EntryBridge().to("cuda:0")
    bridge.load_state_dict(torch.load(args.bridge))
    bridge.eval()

    data = []
    for name, texts in (("code", code_texts()), ("math", math_texts()), ("prose", prose_texts())):
        cut = int(len(texts) * 0.8)
        n = args.per_domain
        tr = to_chunks(tok, texts[:cut], args.seq, n)
        va = to_chunks(tok, texts[cut:], args.seq, max(20, n // 4))
        data.append((name, tr, va))
        print(f"{name}: 训练 {len(tr)} / 留出 {len(va)}", flush=True)

    def nll_tok(logits, ids):
        lg = logits[:, :-1]
        tgt = ids[:, 1:]
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")

    Xs, Ds, Gs = [], [], []
    t0 = time.time()
    gid = 0
    for name, tr, va in data:
        for split, items in (("tr", tr), ("va", va)):
            for ids in items:
                cap = {}
                hs = [lm.layers[CORE].register_forward_pre_hook(
                          lambda m, a, c=cap: c.__setitem__("h12", a[0])),
                      lm.layers[27].register_forward_hook(
                          lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0]))]
                with torch.no_grad():
                    l1 = model(input_ids=ids, use_cache=False).logits.float()
                for h in hs:
                    h.remove()

                hold = {"x": bridge(cap["h12"].detach(), cap["h27"].detach())}

                def pre(m, a, k, hd=hold):
                    return (hd["x"].to(a[0].device, a[0].dtype),) + tuple(a[1:]), k

                hp = lm.layers[CORE].register_forward_pre_hook(pre, with_kwargs=True)
                with torch.no_grad():
                    l2 = model(input_ids=ids, use_cache=False).logits.float()
                hp.remove()

                dv = nll_tok(l1, ids) - nll_tok(l2, ids)
                T = ids.shape[1]
                h27f = cap["h27"].reshape(1, T, 4, HIDDEN).mean(2)[0].float()
                h12f = cap["h12"].reshape(1, T, 4, HIDDEN).mean(2)[0].float().to(h27f.device)
                st = feats(h27f, l1[0], ids[0].tolist(), tok)[: T - 1].clone()
                st[:, 22] = (h27f[: T - 1] - h12f[: T - 1]).norm(dim=-1) / h12f[: T - 1].norm(dim=-1).clamp_min(1e-6)

                Xs.append(torch.cat([h27f[: T - 1].cpu(), st.cpu()], dim=-1))
                Ds.append(dv.cpu())
                Gs.append(torch.full((dv.numel(),), gid))
                gid += 1
                if len(Ds) % 40 == 0:
                    print(f"  {len(Ds)} chunk ({time.time()-t0:.0f}s)", flush=True)

    X, D, G = torch.cat(Xs), torch.cat(Ds), torch.cat(Gs)
    torch.save((X, D, G), r"C:\AI\qwen4-loop-adapter\dv_general.pt")
    print(f"\n数据 {tuple(X.shape)} 平均ΔV={D.mean():.4f} 正比例={(D>0).float().mean():.1%} 组数 {int(G.max())+1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
