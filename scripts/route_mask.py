"""
掩码条件排斥式跨专家路由（替代之前的全局固定 β）。

Pass-1：记录每层每 token 实际选中的 top-8 专家索引
Pass-2：只对那 8 个施加负偏置
          排名 1-2（核心锚点）-> 轻排斥
          排名 3-8（边缘协同）-> 强排斥
        幅度按该 token 的 logit 分布尺度自适应缩放

只训练两个标量（light / strong），其余全部冻结。零延迟（只改 logits）。
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from closed_loop import chunks, gather  # noqa: E402
from loop_probe import build  # noqa: E402

A, B = 12, 27
NEXP = 256


def tok_ce(logits, ids):
    lg = logits[:, :-1]
    tgt = ids[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()

    model, tok = build(args)
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    dev = "cuda:0"

    gates = [lm.layers[i].mlp.gate for i in range(A, B + 1)]
    orig = [g.forward for g in gates]
    print(f"核心层路由器 {len(gates)} 个", flush=True)

    # 两个可训练标量：轻排斥 / 强排斥
    light = nn.Parameter(torch.tensor(0.05, device=dev))
    strong = nn.Parameter(torch.tensor(0.20, device=dev))
    opt = torch.optim.Adam([light, strong], lr=args.lr)
    print("可训练参数：2 个标量", flush=True)

    store = {"idx": {}}

    def make_gate(gi, g):
        def fwd(hidden_states):
            h = hidden_states.reshape(-1, g.hidden_dim)
            logits = F.linear(h, g.weight)
            pen = torch.zeros_like(logits)
            used = store["idx"].get(gi)
            if used is not None:
                # 自适应尺度：按该 token 的 logit 标准差归一化
                scale = logits.detach().std(dim=-1, keepdim=True).clamp_min(1e-3)
                n = min(used.shape[-1], logits.shape[0])
                rows = torch.arange(n, device=logits.device)
                sd = strong.to(scale.device)
                ld = light.to(scale.device)
                pen[rows[:, None], used[:n]] = scale[:n] * sd
                if used.shape[-1] >= 2:
                    pen[rows[:, None], used[:n, :2]] = scale[:n] * ld
            probs = F.softmax(logits + pen, dtype=torch.float, dim=-1)
            top_v, top_i = torch.topk(probs, g.top_k, dim=-1)
            if g.norm_topk_prob:
                top_v = top_v / top_v.sum(dim=-1, keepdim=True)
            return logits, top_v.to(logits.dtype), top_i
        return fwd

    def set_mode(recording=False, applying=False):
        for gi, g in enumerate(gates):
            if recording or applying:
                g.forward = make_gate(gi, g)
            else:
                g.forward = orig[gi]

    def record(ids):
        """Pass-1：跑一遍并记下每层 top-8 索引。"""
        store["idx"] = {}
        hs = []
        for gi, g in enumerate(gates):
            def hook(mod, inp, out, gi=gi):
                if isinstance(out, tuple) and len(out) == 3:
                    store["idx"][gi] = out[2].detach()
            hs.append(g.register_forward_hook(hook))
        set_mode(recording=False)
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False)
        for h in hs:
            h.remove()
        return out.logits.float()

    def apply(ids):
        set_mode(applying=True)
        out = model(input_ids=ids, use_cache=False)
        set_mode(recording=False)
        return out.logits.float()

    files = gather()
    tr = chunks(tok, files, args.seq, 1)[:50]
    va = chunks(tok, files, args.seq, 2)[:25]
    print(f"训练 {len(tr)} / 评估 {len(va)} chunk", flush=True)

    t0 = time.time()
    for step in range(args.steps):
        ids = tr[step % len(tr)]
        l1 = record(ids)
        l2 = apply(ids)
        ce1 = tok_ce(l1, ids).mean()
        ce2 = tok_ce(l2, ids).mean()
        loss = ce2 + 2.0 * F.relu(ce2 - ce1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 20 == 0:
            print(f"  step {step+1:3d} CE1={ce1.item():.4f} CE2={ce2.item():.4f} "
                  f"ΔV={(ce1-ce2).item():+.4f} light={light.item():.3f} "
                  f"strong={strong.item():.3f} ({time.time()-t0:.0f}s)", flush=True)

    A_, C_ = [], []
    with torch.no_grad():
        for ids in va:
            l1 = record(ids)
            l2 = apply(ids)
            A_.append(tok_ce(l1, ids).mean().item())
            C_.append(tok_ce(l2, ids).mean().item())

    a, c = np.mean(A_), np.mean(C_)
    print("\n===== 掩码排斥路由 =====")
    print(f"A 基座单遍    : {a:.4f}")
    print(f"C 换专家第二遍: {c:.4f}")
    print(f"ΔV            : {a-c:+.4f}  ({(a-c)/a:+.2%})")
    print(f"变好的 chunk  : {(np.array(A_) > np.array(C_)).mean():.1%}")
    print(f"最终强度      : light={light.item():.3f} strong={strong.item():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
