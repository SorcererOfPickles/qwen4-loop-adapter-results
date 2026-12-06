"""
早退预算曲线：判官给每个 token 打分，按分数从高到低放行进入第二遍，
逐档统计「放行比例 vs 收益覆盖」。

一次前向遍历同时统计多个档位，避免重复跑。
"""
from __future__ import annotations

import argparse
import importlib.util as _iu
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from closed_loop import chunks, gather  # noqa: E402
from loop_probe import build  # noqa: E402
from train_judge3 import feats  # noqa: E402

CORE, HIDDEN, NSTAT = 12, 2048, 26
RATIOS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]

spec = _iu.spec_from_file_location("sd", r"C:\AI\qwen4-loop-adapter\sidecar_delta.py")
sd = _iu.module_from_spec(spec)
spec.loader.exec_module(sd)
SidecarDelta = sd.SidecarDelta


class Bridge(nn.Module):
    def __init__(self, ns=4, dm=HIDDEN, r=64):
        super().__init__()
        self.ns, self.dm = ns, dm
        self.down = nn.Parameter(torch.zeros(ns, dm, r))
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


def tok_ce(logits, ids):
    lg = logits[:, :-1]
    tgt = ids[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()
    dev = "cuda:0"

    # 1) 判官
    X, D, G = torch.load(r"C:\AI\qwen4-loop-adapter\dv_stack.pt")
    ng = int(G.max()) + 1
    rng = np.random.RandomState(0)
    vg = set(rng.permutation(ng)[: max(2, ng // 5)].tolist())
    is_val = torch.tensor([int(x) in vg for x in G.tolist()])
    tr_idx = is_val.nonzero().squeeze(-1).numpy()
    mu, sdv = X[tr_idx].mean(0), X[tr_idx].std(0).clamp_min(1e-6)
    judge = SidecarDelta().to(dev)
    opt = torch.optim.AdamW(judge.parameters(), lr=3e-4, weight_decay=0.01)
    Xtr, Dtr = ((X[tr_idx] - mu) / sdv).to(dev), D[tr_idx].to(dev)
    for ep in range(6):
        judge.train()
        idx = torch.randperm(len(Dtr), device=dev)
        for s in range(0, len(idx), 512):
            b = idx[s:s + 512]
            sc, dl = judge(Xtr[b])
            p1, p2 = torch.randperm(len(b), device=dev), torch.randperm(len(b), device=dev)
            loss = F.huber_loss(dl, Dtr[b], delta=0.5) - 0.5 * (
                F.logsigmoid(sc[p1] - sc[p2]) * torch.tanh((Dtr[b][p1] - Dtr[b][p2]) / 0.3).clamp_min(0)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    judge.eval()
    print("判官就绪", flush=True)

    # 2) 模型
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

    bridge = Bridge().to(dev)
    bridge.load_state_dict(torch.load(r"C:\AI\qwen4-loop-adapter\bridge_v1.0-T2_LOCKED.pt"))
    bridge.eval()

    files = gather()
    va = chunks(tok, files, args.seq, 2)[:25]
    print(f"评估 {len(va)} chunk", flush=True)

    acc = {r: [] for r in RATIOS}
    base_all, full_all = [], []

    with torch.no_grad():
        for ids in va:
            cap = {}
            h12h = lm.layers[CORE].register_forward_pre_hook(lambda m, a, c=cap: c.__setitem__("h12", a[0]))
            h27h = lm.layers[27].register_forward_hook(
                lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0]))
            l1 = model(input_ids=ids, use_cache=False).logits.float()
            h12h.remove(); h27h.remove()

            hold = {"x": bridge(cap["h12"].detach(), cap["h27"].detach())}

            def pre12(mod, a, k, hd=hold):
                return (hd["x"].to(a[0].device, a[0].dtype),) + tuple(a[1:]), k

            hp = lm.layers[CORE].register_forward_pre_hook(pre12, with_kwargs=True)
            l2 = model(input_ids=ids, use_cache=False).logits.float()
            hp.remove()

            c1 = tok_ce(l1, ids)
            c2 = tok_ce(l2, ids)
            T = ids.shape[1]
            h27f = cap["h27"].reshape(1, T, 4, HIDDEN).mean(2)[0].float()
            h12f = cap["h12"].reshape(1, T, 4, HIDDEN).mean(2)[0].float().to(h27f.device)
            st = feats(h27f, l1[0], ids[0].tolist(), tok)[: T - 1].clone()
            st[:, 22] = (h27f[: T - 1] - h12f[: T - 1]).norm(dim=-1) / h12f[: T - 1].norm(dim=-1).clamp_min(1e-6)
            x = torch.cat([h27f[: T - 1].cpu(), st.cpu()], dim=-1)
            xn = ((x - mu) / sdv).to(dev)
            sc, _ = judge(xn)
            sc = sc.reshape(-1)

            base_all.append(c1.mean().item())
            full_all.append(c2.mean().item())
            order = torch.argsort(sc, descending=True)
            for r in RATIOS:
                k = max(1, int(order.numel() * r))
                sel = torch.zeros(order.numel(), dtype=torch.bool, device=sc.device)
                sel[order[:k]] = True
                acc[r].append(torch.where(sel, c2, c1).mean().item())

    a, b = np.mean(base_all), np.mean(full_all)
    print("\n===== 早退预算曲线 =====")
    print(f"T=1 基准 CE: {a:.4f}   全量 T=2: {b:.4f}  ({(a-b)/a:+.2%})\n")
    print(f"{'放行比例':>8} {'CEmix':>9} {'相对T=1':>9} {'覆盖收益':>9}")
    for r in RATIOS:
        c = np.mean(acc[r])
        cov = (a - c) / (a - b) * 100 if a > b else float("nan")
        print(f"{r*100:>7.0f}% {c:>9.4f} {(a-c)/a:>+8.2%} {cov:>8.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
