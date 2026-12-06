"""
用通用桥的 ΔV 数据训练判官（残差结构）。

score = w_ent · 词表熵 + delta_head(h27, stats)
损失   = Huber(预测ΔV, 真实ΔV) + 0.5 · pairwise ranking
输出   = 捕获率曲线（放行 30/50/70% 各能捕获多少正向 ΔV）
"""
from __future__ import annotations

import argparse
import importlib.util as _iu

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

spec = _iu.spec_from_file_location("sd", r"C:\AI\qwen4-loop-adapter\sidecar_delta.py")
sd = _iu.module_from_spec(spec)
spec.loader.exec_module(sd)
SidecarDelta = sd.SidecarDelta
ENT_COL = sd.ENT_COL


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=r"C:\AI\qwen4-loop-adapter\dv_general.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", type=str, default=r"C:\AI\qwen4-loop-adapter\judge_general.pt")
    args = ap.parse_args()

    X, D, G = torch.load(args.data)
    print(f"数据 {tuple(X.shape)}  平均ΔV {D.mean():.4f}  正比例 {(D>0).float().mean():.1%}")

    ng = int(G.max()) + 1
    rng = np.random.RandomState(0)
    vg = set(rng.permutation(ng)[: max(2, ng // 5)].tolist())
    is_val = torch.tensor([int(x) in vg for x in G.tolist()])
    tr_idx = (~is_val).nonzero().squeeze(-1)
    va_idx = is_val.nonzero().squeeze(-1)
    print(f"组 {ng} 个 → 训练 {len(tr_idx)} token / 验证 {len(va_idx)} token")

    mu = X[tr_idx].mean(0)
    sdv = X[tr_idx].std(0).clamp_min(1e-6)
    Xn = (X - mu) / sdv

    dev = "cuda:0"
    judge = SidecarDelta().to(dev)
    print(f"参数量 {sum(p.numel() for p in judge.parameters()):,}")
    opt = torch.optim.AdamW(judge.parameters(), lr=3e-4, weight_decay=0.01)

    Xtr, Dtr = Xn[tr_idx].to(dev), D[tr_idx].to(dev)
    Xva, Dva = Xn[va_idx].to(dev), D[va_idx].to(dev)

    best = -1.0
    for ep in range(args.epochs):
        judge.train()
        idx = torch.randperm(len(Dtr), device=dev)
        tot = 0.0
        for s in range(0, len(idx), 512):
            b = idx[s:s + 512]
            score, delta = judge(Xtr[b])
            p1, p2 = torch.randperm(len(b), device=dev), torch.randperm(len(b), device=dev)
            loss = F.huber_loss(delta, Dtr[b], delta=0.5) - 0.5 * (
                F.logsigmoid(score[p1] - score[p2]) *
                torch.tanh((Dtr[b][p1] - Dtr[b][p2]) / 0.3).clamp_min(0)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()

        judge.eval()
        with torch.no_grad():
            score, _ = judge(Xva)
        out = []
        for r in (0.3, 0.5, 0.7):
            k = int(len(Dva) * r)
            top = score.topk(k).indices
            cap = Dva[top].sum() / Dva.clamp_min(0).sum()
            out.append(f"{r*100:.0f}%:{cap:.3f}")
        ens = Xva[:, ENT_COL]
        top_e = ens.topk(int(len(Dva) * 0.7)).indices
        cap_e = Dva[top_e].sum() / Dva.clamp_min(0).sum()
        best_cap = Dva[score.topk(int(len(Dva) * 0.7)).indices].sum() / Dva.clamp_min(0).sum()
        tag = ""
        if best_cap > best:
            best = best_cap
            torch.save({"state": judge.state_dict(), "mu": mu, "sd": sdv}, args.out)
            tag = " ★saved"
        print(f"  ep{ep+1:2d} loss={tot/max(1,len(idx)//512):.4f} 捕获率 {' '.join(out)} "
              f"| 纯熵70%:{cap_e:.3f}{tag}", flush=True)

    print(f"\n判官已存 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
