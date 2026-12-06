"""
多头跨遍混合 v2：T=3 + rank 64/64。

结构（对齐 jasontitus/loopedqwen）：
    L12 入口桥（rank 64，四流独立）
    L15/19/23/27 四个边界混合器（rank 64，源为上一遍 core_exit）
    T ∈ {1,2,3}

全部 up 零初始化 -> 第 0 步严格等于单遍。
按留出文件上的 NLL 选 checkpoint。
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
from closed_loop import chunks, gather  # noqa: E402
from loop_probe import build  # noqa: E402

CORE, HIDDEN, NS = 12, 2048, 4
BOUNDS = [15, 19, 23, 27]
R = 64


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


class CrossPassMixer(nn.Module):
    def __init__(self, ns=NS, dm=HIDDEN, r=R):
        super().__init__()
        self.ns, self.dm = ns, dm
        self.down = nn.Parameter(torch.randn(ns, dm, r) / math.sqrt(dm))
        self.up = nn.Parameter(torch.zeros(ns, r, dm))

    def forward(self, h_cur, h_exit):
        tgt = h_cur.device
        a = h_cur.to(self.down.device).float()
        b = h_exit.to(self.down.device).float()
        B, T, _ = a.shape
        sa = a.view(B, T, self.ns, self.dm)
        sb = b.view(B, T, self.ns, self.dm)
        z = torch.einsum("btsd,sdr->btsr", sb - sa, self.down)
        out = sa + torch.einsum("btsr,srd->btsd", z, self.up)
        return out.reshape(B, T, -1).to(tgt)


def nll_of(logits, ids):
    lg = logits[:, :-1]
    tgt = ids[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.25)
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

    files = gather()
    n = len(files)
    cut = int(n * (1 - args.holdout))
    tr = chunks(tok, files[:cut], args.seq, 1)
    va = chunks(tok, files[cut:], args.seq, 1)
    print(f"训练 {len(tr)} chunk / 留出 {len(va)} chunk（按文件隔离）", flush=True)
    if not tr or not va:
        return 1

    entry = EntryBridge().to("cuda:0")
    mixers = nn.ModuleList([CrossPassMixer().to("cuda:0") for _ in BOUNDS])
    params = list(entry.parameters()) + [p for m in mixers for p in m.parameters()]
    print(f"可训练 {sum(p.numel() for p in params):,}  rank={R}  T=3", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: max(0.1, 1 - s / max(1, args.steps)))

    def one_pass(ids, injects=None, train=False):
        cap, hs = {}, []

        def cap12(m, a, c=cap):
            c["h12"] = a[0]

        hs.append(lm.layers[CORE].register_forward_pre_hook(cap12))
        for b in BOUNDS:
            hs.append(lm.layers[b].register_forward_pre_hook(
                lambda m, a, b=b, c=cap: c.__setitem__(f"in{b}", a[0])))
        hs.append(lm.layers[27].register_forward_hook(
            lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0])))

        if injects:
            for key, val in injects.items():
                layer = CORE if key == "entry" else key

                def mk(v):
                    def pre(m, a, k):
                        return (v.to(a[0].device, a[0].dtype),) + tuple(a[1:]), k
                    return pre
                hs.append(lm.layers[layer].register_forward_pre_hook(mk(val), with_kwargs=True))

        with torch.set_grad_enabled(train):
            logits = model(input_ids=ids, use_cache=False).logits.float()
        for h in hs:
            h.remove()
        return logits, cap

    def build_injects(cap):
        inj = {"entry": entry(cap["h12"].detach(), cap["h27"].detach())}
        for b, mx in zip(BOUNDS, mixers):
            inj[b] = mx(cap[f"in{b}"].detach(), cap["h27"].detach())
        return inj

    def run_t(ids, T, train=False):
        outs, caps = [], []
        cap = None
        for t in range(T):
            inj = build_injects(cap) if cap is not None else None
            last = (t == T - 1)          # 只有最后一遍保留计算图，省显存
            logits, cap = one_pass(ids, injects=inj, train=(train and last))
            outs.append(logits)
            caps.append(cap)
        return outs, caps

    def held_nll():
        v2, v3 = [], []
        for ids in va:
            outs, _ = run_t(ids, 3, train=False)
            v2.append(nll_of(outs[1], ids).item())
            v3.append(nll_of(outs[2], ids).item())
        return float(np.mean(v2)), float(np.mean(v3))

    t0 = time.time()
    best3, best_state = float("inf"), None
    for step in range(args.steps):
        ids = tr[step % len(tr)]
        outs, _ = run_t(ids, 3, train=True)
        with torch.no_grad():
            ce1 = nll_of(outs[0], ids).detach()
            ce2 = nll_of(outs[1], ids).detach()
        ce3 = nll_of(outs[2], ids)
        loss = ce3 + 2.0 * F.relu(ce3 - ce1)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()

        if (step + 1) % 25 == 0:
            n2, n3 = held_nll()
            tag = ""
            if n3 < best3:
                best3 = n3
                best_state = {**{f"entry.{k}": v.detach().clone() for k, v in entry.state_dict().items()},
                              **{f"mix{i}.{k}": v.detach().clone()
                                 for i, m in enumerate(mixers) for k, v in m.state_dict().items()}}
                tag = " ★best"
            print(f"  step {step+1:3d} ce3={ce3.item():.4f} 留出NLL T2={n2:.5f} "
                  f"T3={n3:.5f}{tag} ({time.time()-t0:.0f}s)", flush=True)

    if best_state:
        torch.save(best_state, r"C:\AI\qwen4-loop-adapter\multimix_t3_best.pt")

    A, B2, C3 = [], [], []
    for ids in va:
        outs, _ = run_t(ids, 3, train=False)
        A.append(nll_of(outs[0], ids).item())
        B2.append(nll_of(outs[1], ids).item())
        C3.append(nll_of(outs[2], ids).item())
    a, b, c = float(np.mean(A)), float(np.mean(B2)), float(np.mean(C3))
    print("\n===== 多头混合 T=3 · 留出评估 =====")
    print(f"T=1 NLL : {a:.5f}")
    print(f"T=2 NLL : {b:.5f}   增益 {a-b:+.5f} ({(a-b)/a:+.2%})")
    print(f"T=3 NLL : {c:.5f}   相对T2 {b-c:+.5f}   相对T1 {a-c:+.5f} ({(a-c)/a:+.2%})")
    print(f"T=3 变好比例: {(np.array(A) > np.array(C3)).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
