"""
残差注入式真循环（按 Gemini 方案的 HyperStreamZeroBridge 实现）。

h_in_2 = h_12 + Σ_stream up_s(down_s(h27_s - h12_s)) + step_emb_2

ups 全部零初始化 -> 开局第二遍严格等于第一遍，ΔV 从 0 起步不倒退。
参数量约 106 万，基座与其余全部冻结。
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from closed_loop import chunks, gather  # noqa: E402
from loop_probe import build  # noqa: E402

CORE, NSTREAM, DMODEL, RANK = 12, 4, 2048, 64


class HyperStreamZeroBridge(nn.Module):
    def __init__(self, num_streams=NSTREAM, d_model=DMODEL, rank=RANK):
        super().__init__()
        self.ns, self.dm = num_streams, d_model
        self.down = nn.Parameter(torch.randn(num_streams, d_model, rank) / math.sqrt(d_model))
        self.up = nn.Parameter(torch.zeros(num_streams, rank, d_model))
        self.step_emb = nn.Parameter(torch.zeros(1, 1, num_streams, d_model))

    def forward(self, h12, h27):
        # h_12 在第 12 层所在卡、h_27 在第 27 层所在卡，先统一到本模块所在卡
        tgt = h12.device
        h12 = h12.to(self.down.device)
        h27 = h27.to(self.down.device)
        B, T, _ = h12.shape
        s12 = h12.view(B, T, self.ns, self.dm).float()
        s27 = h27.view(B, T, self.ns, self.dm).float()
        z = torch.einsum("btsd,sdr->btsr", s27 - s12, self.down)
        out = s12 + torch.einsum("btsr,srd->btsd", z, self.up) + self.step_emb
        return out.reshape(B, T, -1).to(tgt)


def tok_ce(logits, ids):
    lg = logits[:, :-1]
    tgt = ids[:, 1:]
    return torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()

    model, tok = build(args)
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    dev = "cuda:0"

    bridge = HyperStreamZeroBridge().to(dev)
    print(f"可训练 {sum(p.numel() for p in bridge.parameters()):,}", flush=True)

    files = gather()
    tr = chunks(tok, files, args.seq, 1)[:80]
    va = chunks(tok, files, args.seq, 2)[:40]
    print(f"训练 {len(tr)} / 评估 {len(va)} chunk", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr)

    def two_passes(ids):
        cap = {}
        h12 = lm.layers[CORE].register_forward_pre_hook(
            lambda m, a, c=cap: c.__setitem__("h12", a[0]))
        h27 = lm.layers[27].register_forward_hook(
            lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0]))
        out1 = model(input_ids=ids, use_cache=False)
        h12.remove()
        h27.remove()

        hold = {"x": bridge(cap["h12"].detach(), cap["h27"].detach())}

        def pre12(mod, a, k, hd=hold):
            return (hd["x"].to(a[0].device, a[0].dtype),) + tuple(a[1:]), k

        hp = lm.layers[CORE].register_forward_pre_hook(pre12, with_kwargs=True)
        out2 = model(input_ids=ids, use_cache=False)
        hp.remove()
        return out1.logits.float(), out2.logits.float()

    model.eval()
    t0 = time.time()
    for step in range(args.steps):
        ids = tr[step % len(tr)]
        l1, l2 = two_passes(ids)
        ce1 = tok_ce(l1, ids).mean()
        ce2 = tok_ce(l2, ids).mean()
        loss = ce2 + 2.0 * torch.relu(ce2 - ce1)      # 主目标 + 防倒退铰链
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        if (step + 1) % 10 == 0:
            print(f"  step {step+1:3d} CE1={ce1.item():.4f} CE2={ce2.item():.4f} "
                  f"ΔV={(ce1-ce2).item():+.4f} ({time.time()-t0:.0f}s)", flush=True)

    print("\n评估中 ...", flush=True)
    A, C = [], []
    with torch.no_grad():
        for ids in va:
            l1, l2 = two_passes(ids)
            A.append(tok_ce(l1, ids).mean().item())
            C.append(tok_ce(l2, ids).mean().item())

    a, c = np.mean(A), np.mean(C)
    print("\n===== 残差注入循环 =====")
    print(f"A 基座单遍      : {a:.4f}")
    print(f"C 注入后第二遍  : {c:.4f}")
    print(f"ΔV              : {a-c:+.4f}  ({(a-c)/a:+.2%})")
    print(f"变好的 chunk    : {(np.array(A) > np.array(C)).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
