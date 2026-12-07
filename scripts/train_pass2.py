"""
Pass-2 独享适配器 + 错位聚焦损失（Gemini 方案落地版）

结构
    Pass-1 : 100% 原生底座（LoRA 与 Δγ 全部关闭，bit-for-bit）
    Pass-2 : L12–27 独享 LoRA（in_proj_qkv / in_proj_z / out_proj / q,k,v,o_proj
             / shared_expert.{gate,up,down}_proj）+ 逐层 RMSNorm Δγ

损失（核心）
    错位（P1 错 或 置信度 < 0.7）: CE(P2, y)
    稳位（P1 高置信答对）        : KL(P1 || P2)   ← 堵死"提高置信度降 loss"的捷径

显存
    L12–39 手动 checkpoint（含冻结的 L28–39，梯度必须穿过去）
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402

CORE_A, CORE_B = 12, 27
GSM = r"C:\AI\qwen4-loop-adapter\corpus\gsm8k_train.jsonl"

# 全局开关：False 时所有适配器直通（Pass-1 严格原生）
PASS2 = [False]


# ---------------- 可训练部件 ----------------

class LoRALinear(nn.Module):
    """手写 LoRA：PASS2 关闭时直接返回底座输出，零分支误差。"""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.r, self.scaling = r, alpha / r
        self.drop = nn.Dropout(dropout)
        dev, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.zeros(r, base.in_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x):
        out = self.base(x)
        if not PASS2[0]:
            return out
        h = self.drop(x).to(torch.float32) @ self.A.t()
        return out + (h @ self.B.t()).to(out.dtype) * self.scaling


class NormGain(nn.Module):
    """逐层 RMSNorm 缩放：y * (1 + Δγ)，Δγ 零初始化。

    注意：部分 norm 的权重维度是 hidden(2048)，输出却是四流拼起来的 8192。
    所以 Δγ 只在**第一次前向**按实际输出维度创建一次，之后不再重新赋值
    （重新赋值会换掉 Parameter 对象，导致梯度断链 + 显存持续增长）。
    """

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.dgamma = None

    def forward(self, x=None, *a, **k):
        out = self.base(x, *a, **k)
        if not PASS2[0]:
            return out
        t = out if torch.is_tensor(out) else out[0]
        if self.dgamma is None:
            self.dgamma = nn.Parameter(
                torch.zeros(t.shape[-1], device=t.device, dtype=torch.float32))
        g = self.dgamma
        if g.numel() != t.shape[-1]:
            # 维度不同：按最后一维对齐（重复或截断），不新建参数
            reps = (t.shape[-1] + g.numel() - 1) // g.numel()
            g = g.repeat(reps)[: t.shape[-1]]
        y = t * (1.0 + g.to(t.device, t.dtype))
        if torch.is_tensor(out):
            return y
        return (y,) + tuple(out[1:])


def mount(model, r: int, alpha: int, dropout: float):
    lm = model.model.language_model
    lora_names = []
    gain_names = []

    lora_targets = ("in_proj_qkv", "in_proj_z", "out_proj",
                    "q_proj", "k_proj", "v_proj", "o_proj")
    shared_targets = ("gate_proj", "up_proj", "down_proj")

    for i in range(CORE_A, CORE_B + 1):
        L = lm.layers[i]
        # 注意力投影
        for path in ("linear_attn", "self_attn"):
            blk = getattr(L, path, None)
            if blk is None:
                continue
            for n in lora_targets:
                m = getattr(blk, n, None)
                if isinstance(m, nn.Linear):
                    setattr(blk, n, LoRALinear(m, r, alpha, dropout))
                    lora_names.append(f"L{i}.{path}.{n}")
        # shared expert
        mlp = getattr(L, "mlp", None)
        se = getattr(mlp, "shared_expert", None) if mlp is not None else None
        if se is not None:
            for n in shared_targets:
                m = getattr(se, n, None)
                if isinstance(m, nn.Linear):
                    setattr(se, n, LoRALinear(m, r, alpha, dropout))
                    lora_names.append(f"L{i}.shared_expert.{n}")
        # 三处 norm 的 Δγ
        for holder, attr in (("linear_attn", "norm"),
                             ("attn_hyper_connection", "hc_norm"),
                             ("mlp_hyper_connection", "hc_norm")):
            h = getattr(L, holder, None)
            if h is None:
                continue
            m = getattr(h, attr, None)
            if m is not None and not isinstance(m, NormGain):
                setattr(h, attr, NormGain(m))
                gain_names.append(f"L{i}.{holder}.{attr}")
    return lora_names, gain_names


# ---------------- 数据 ----------------

def build_data(tok, n, max_len):
    items = []
    with open(GSM, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            it = json.loads(line)
            sol = it["answer"]
            if "####" not in sol:
                continue
            body, gold = sol.split("####")[0].strip(), sol.split("####")[1].strip()
            text = (f"Q: {it['question'].strip()}\n"
                    f"A: {body}\nThe answer is {gold}.")
            items.append(text)
            if len(items) >= n * 3:
                break

    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    out = []
    for t in items:
        ids = tok(t, add_special_tokens=False).input_ids + [eos]
        if len(ids) < 40 or len(ids) > max_len:
            continue
        # 统一填充到固定长度：每次分配尺寸相同，避免显存碎片
        ids = ids + [pad] * (max_len - len(ids))
        out.append(torch.tensor([ids], device="cuda:0"))
        if len(out) >= n:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=384, dest="max_len")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4, dest="lr_lora")
    ap.add_argument("--lr-gain", type=float, default=5e-4, dest="lr_gain")
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--conf", type=float, default=0.7)
    ap.add_argument("--smoke", action="store_true", help="只跑一步，检查显存与损失")
    ap.add_argument("--save-every", type=int, default=0, dest="save_every")
    ap.add_argument("--ckpt", type=str, default="all", choices=["none", "tail", "all"])
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    # build() 需要的参数
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--ratio", type=float, default=0.45)
    ap.add_argument("--dispatch", action="store_true")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()

    model, tok = build(args)
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model

    lora_names, gain_names = mount(model, 16, 32, 0.0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    print(f"挂载 LoRA {len(lora_names)} 处 / Δγ {len(gain_names)} 处", flush=True)
    print(f"可训练 {n_tr:,}", flush=True)

    # L12–39 手动 checkpoint（可用 --ckpt 关闭）
    _ranges = {"none": range(0), "tail": range(28, 40), "all": range(CORE_A, 40)}
    ckpt_range = _ranges[args.ckpt]
    for i in ckpt_range:
        lay = lm.layers[i]
        orig = lay.forward

        def wrapped(*a, _o=orig, **k):
            return torch.utils.checkpoint.checkpoint(_o, *a, use_reentrant=False, **k)

        lay.forward = wrapped

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    data = build_data(tok, args.n, args.max_len)
    print(f"样本 {len(data)} 条（max_len {args.max_len}）", flush=True)
    if not data:
        print("数据不足")
        return 1

    # 预热一次前向，让 Δγ 按真实输出维度创建出来
    PASS2[0] = True
    with torch.no_grad():
        model(input_ids=data[0], use_cache=False)
    PASS2[0] = False

    gain_params = [m.dgamma for m in model.modules() if isinstance(m, NormGain)
                   and isinstance(getattr(m, "dgamma", None), nn.Parameter)]
    gain_ids = {id(g) for g in gain_params}
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in gain_ids]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.0},
        {"params": gain_params, "lr": args.lr_gain, "weight_decay": 0.0},
    ])
    print(f"LoRA 参数 {sum(p.numel() for p in lora_params):,} / Δγ 参数 {sum(p.numel() for p in gain_params):,}", flush=True)

    t0 = torch.cuda.Event(True)
    stats = {"ce": 0.0, "kl": 0.0, "n_err": 0, "n_tok": 0}

    for step in range(args.steps):
        opt.zero_grad()
        for a in range(args.accum):
            ids = data[(step * args.accum + a) % len(data)]

            # ---- Pass-1：严格原生 ----
            PASS2[0] = False
            with torch.no_grad():
                p1_logits = model(input_ids=ids, use_cache=False).logits.float()

            # ---- Pass-2：适配器开启 ----
            PASS2[0] = True
            p2_logits = model(input_ids=ids, use_cache=False).logits.float()
            PASS2[0] = False

            lg1 = p1_logits[:, :-1]
            lg2 = p2_logits[:, :-1]
            tgt = ids[:, 1:]

            p1 = torch.softmax(lg1, dim=-1)
            conf, pred = p1.max(dim=-1)
            wrong = (pred != tgt)
            valid = (tgt != pad_id)                        # 排除填充位
            err_mask = (wrong | (conf < args.conf)) & valid   # 错位
            ok_mask = (~err_mask) & valid                     # 稳位

            n_err = int(err_mask.sum())
            stats["n_err"] += n_err
            stats["n_tok"] += int(valid.sum())

            loss = 0.0
            if err_mask.any():
                ce = F.cross_entropy(lg2[err_mask], tgt[err_mask])
                loss = loss + ce / args.accum
                stats["ce"] += ce.item()
            if ok_mask.any():
                logp2 = F.log_softmax(lg2[ok_mask], dim=-1)
                kl = F.kl_div(logp2, p1[ok_mask], reduction="batchmean")
                loss = loss + (args.lam * kl) / args.accum
                stats["kl"] += kl.item()

            if isinstance(loss, float):
                continue
            loss.backward()
            del p1_logits, p2_logits, lg1, lg2, p1
            torch.cuda.empty_cache()

        torch.nn.utils.clip_grad_norm_([p for p in trainable], 1.0)
        opt.step()

        m0 = torch.cuda.max_memory_allocated(0) / 1024**3
        m1 = torch.cuda.max_memory_allocated(1) / 1024**3
        err_rate = stats["n_err"] / max(1, stats["n_tok"])
        print(f"step {step+1}/{args.steps}  CE={stats['ce']/args.accum:.4f}  "
              f"KL={stats['kl']/args.accum:.4f}  错位率={err_rate:.1%}  "
              f"峰值 {m0:.2f}/{m1:.2f} GiB", flush=True)
        stats = {"ce": 0.0, "kl": 0.0, "n_err": 0, "n_tok": 0}
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save({"lora": {n: q.detach().cpu() for n, q in model.named_parameters()
                                 if q.requires_grad and id(q) not in gain_ids},
                        "gain": [g.detach().cpu() for g in gain_params]},
                       rf"C:\AI\qwen4-loop-adapter\pass2_step{step+1}.pt")
            print(f"  已存 pass2_step{step+1}.pt", flush=True)
        if args.smoke:
            break

    torch.save({"lora": {n: p.detach().cpu() for n, p in model.named_parameters()
                         if p.requires_grad and id(p) not in gain_ids},
                "gain": [g.detach().cpu() for g in gain_params]},
               r"C:\AI\qwen4-loop-adapter\pass2_adapter.pt")
    print("已保存 pass2_adapter.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
