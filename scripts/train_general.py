"""
通用桥：代码 / 数学 / 文字 三领域混合训练，分领域评估。

语料
    代码  site-packages 的 .py
    数学  GSM8K（每 8 道题打包成一个伪文件，便于文件级切分）
    文字  中文记忆 md + site-packages 的 README/文档 md

评估：三个领域各自留出 20% 文件，分别测 T=1 vs T=2 的 NLL
     -> 三个都降 = 通用桥成立
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402

CORE, HIDDEN, NS = 12, 2048, 4
R = 32
SP = r"C:\AI\qwen4-loop-adapter\.venv\Lib\site-packages"
CORPUS = r"C:\AI\qwen4-loop-adapter\corpus"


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


def math_texts():
    """把 GSM8K 打包成伪文件，每个 8 题。"""
    out = []
    with open(f"{CORPUS}\\gsm8k_train.jsonl", encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    for i in range(0, len(items), 8):
        buf = []
        for it in items[i:i + 8]:
            buf.append("Question: " + it["question"].strip())
            sol = it["answer"].split("####")[0].strip()
            buf.append("Solution: " + sol)
        out.append("\n\n".join(buf))
    return out


def prose_texts(limit=1500):
    """中文小说切成 2000 字的伪文档，纯正文语料。"""
    import os
    d = r"C:\AI\qwen4-loop-adapter\corpus\novels"
    out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        t = open(os.path.join(d, fn), encoding="utf-8", errors="ignore").read()
        t = t.replace("\r\n", "\n")
        for i in range(0, len(t) - 2000, 2000):
            seg = t[i:i + 2000]
            if seg.count("\n") < 5:
                continue
            out.append(seg)
    rng = random.Random(3)
    rng.shuffle(out)
    return out[:limit]


def code_texts(limit=1200):
    pats = [rf"{SP}\transformers\**\*.py", rf"{SP}\torch\**\*.py", rf"{SP}\sympy\**\*.py"]
    fs = []
    for p in pats:
        fs += glob.glob(p, recursive=True)
    fs = sorted(set(fs))
    rng = random.Random(1)
    rng.shuffle(fs)
    out = []
    for fp in fs[:limit]:
        try:
            t = open(fp, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(t) > 500:
            out.append(t)
    return out


def to_chunks(tok, texts, seq, cap=60):
    out = []
    for t in texts:
        ids = tok(t, truncation=False).input_ids
        if len(ids) < 40:
            continue
        s = max(0, (len(ids) // 2) - seq // 2)
        seg = ids[s:s + seq]
        if len(seg) >= 32:
            out.append(torch.tensor([seg], device="cuda:0"))
        if len(out) >= cap:
            break
    return out


def nll_of(logits, ids):
    lg = logits[:, :-1]
    tgt = ids[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--per-domain", type=int, default=500, dest="per_domain")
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

    # 每个领域：前 80% 训，后 20% 留出
    dom = {}
    for name, texts in (("code", code_texts()), ("math", math_texts()), ("prose", prose_texts())):
        cut = int(len(texts) * 0.8)
        n = args.per_domain
        tr = to_chunks(tok, texts[:cut], args.seq, n)
        va = to_chunks(tok, texts[cut:], args.seq, max(15, n // 2))
        dom[name] = (tr, va)
        print(f"{name}: 训练 {len(tr)} / 留出 {len(va)}", flush=True)

    train_all = [c for n, _ in dom.values() for c in n]
    random.Random(7).shuffle(train_all)
    if len(train_all) < 30:
        print("训练数据不足")
        return 1
    print(f"混合训练集 {len(train_all)} chunk", flush=True)

    bridge = EntryBridge().to("cuda:0")
    print(f"可训练 {sum(p.numel() for p in bridge.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    def two_pass(ids, train=False):
        cap = {}
        hs = [lm.layers[CORE].register_forward_pre_hook(lambda m, a, c=cap: c.__setitem__("h12", a[0])),
              lm.layers[27].register_forward_hook(
                  lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0]))]
        with torch.set_grad_enabled(train):
            l1 = model(input_ids=ids, use_cache=False).logits.float()
        for h in hs:
            h.remove()
        hold = {"x": bridge(cap["h12"].detach(), cap["h27"].detach())}

        def pre(m, a, k, hd=hold):
            return (hd["x"].to(a[0].device, a[0].dtype),) + tuple(a[1:]), k

        hp = lm.layers[CORE].register_forward_pre_hook(pre, with_kwargs=True)
        with torch.set_grad_enabled(train):
            l2 = model(input_ids=ids, use_cache=False).logits.float()
        hp.remove()
        return l1, l2

    def eval_domains():
        res = {}
        for name, (_, va) in dom.items():
            a, c = [], []
            for ids in va[:30]:
                l1, l2 = two_pass(ids, train=False)
                a.append(nll_of(l1, ids).item())
                c.append(nll_of(l2, ids).item())
            res[name] = (float(np.mean(a)), float(np.mean(c)))
        return res

    t0 = time.time()
    best, best_sd = float("inf"), None
    for step in range(args.steps):
        opt.zero_grad()
        for a in range(args.accum):
            ids = train_all[(step * args.accum + a) % len(train_all)]
            l1, l2 = two_pass(ids, train=True)
            with torch.no_grad():
                ce1 = nll_of(l1, ids).detach()
            ce2 = nll_of(l2, ids)
            loss = (ce2 + 2.0 * F.relu(ce2 - ce1)) / args.accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step(); sched.step()

        if (step + 1) % 50 == 0:
            r = eval_domains()
            avg = np.mean([v[1] for v in r.values()])
            tag = ""
            if avg < best:
                best = avg
                best_sd = {k: v.detach().clone() for k, v in bridge.state_dict().items()}
                tag = " ★best"
            msg = " ".join(f"{k}={v[1]:.4f}" for k, v in r.items())
            print(f"  step {step+1:3d} {msg} 平均={avg:.4f}{tag} ({time.time()-t0:.0f}s)", flush=True)

    r = eval_domains()
    print("\n===== 通用桥 · 分领域评估 =====")
    for k, (a, c) in r.items():
        print(f"{k:6s} T=1 {a:.4f} -> T=2 {c:.4f}   增益 {a-c:+.4f} ({(a-c)/a:+.2%})")
    if best_sd:
        torch.save({("step" if k == "step_emb" else k): v for k, v in best_sd.items()},
                   r"C:\AI\qwen4-loop-adapter\bridge_general.pt")
        print(f"\n已存 bridge_general.pt（最佳平均 {best:.4f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
