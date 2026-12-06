"""
小判官（带记忆）的输入特征抽取器：把模型内部状态整理成约定的四路张量。

产出（每个 batch）：
    h27      [B, T, 2048]  fp16   第 27 层输出（Core 出口）的隐状态
    stats    [B, T, 4]     fp16   4 个标量特征
    M_k      [B, 16, 384]  fp16   工作记忆槽（此处为零初始化，训练时更新）
    Z_hist   [B, 10, 384]  fp16   历史指纹（此处为零，接上会话历史后填入）

stats 的四列：
    0: ||h27 - h_anchor|| / ||h_anchor||     Core 区间特征变化率
    1: 第 27 层 MoE 路由的归一化香农熵
    2: 结构十字路口掩码（1=代码/JSON/思考槽, -1=纯空白缩进, 0=普通）
    3: 上一轮工具是否报错（1=报错, 0=正常）
"""
from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402

CORE_IN, CORE_OUT = 12, 27      # h_anchor 取自 12 层入口，h27 取自 27 层出口
HIDDEN, MEM_SLOTS, MEM_DIM, HIST = 2048, 16, 384, 10

CODE_HINTS = ("if", "else", "return", "def", "for", "while", ":", "{", "}", "(", ")",
              "class", "import", "<|thought|>", "```")


def struct_mask(tok, ids: torch.Tensor) -> torch.Tensor:
    """逐 token 打结构标记：1 关键节点 / -1 纯空白 / 0 普通。"""
    out = torch.zeros(ids.shape, dtype=torch.float32)
    toks = tok.convert_ids_to_tokens(ids[0].tolist())
    for i, t in enumerate(toks):
        raw = t.replace("Ġ", " ").replace("▁", " ")
        if raw.strip() == "":
            out[0, i] = -1.0
            continue
        low = raw.lower()
        if any(h in low for h in CODE_HINTS):
            out[0, i] = 1.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=48)
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()

    model, tok = build(args)
    lm = model.model.language_model
    print("模型就绪", flush=True)

    prompts = [
        "def add(a, b):\n    return a + b\n\nparse the JSON: {\"x\": 1}\n",
        "The committee postponed the vote after three objections were raised.",
    ]

    with torch.no_grad():
        for pi, text in enumerate(prompts):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.seq).input_ids.cuda(0)
            B, T = ids.shape
            cap = {}

            h1 = lm.layers[CORE_IN].register_forward_pre_hook(
                lambda m, a, c=cap: c.__setitem__("anchor", (a[0] if a else None))
            )
            h2 = lm.layers[CORE_OUT].register_forward_hook(
                lambda m, i, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0])
            )
            gate = lm.layers[CORE_OUT].mlp.gate
            h3 = gate.register_forward_pre_hook(
                lambda m, a, c=cap: c.__setitem__("gate_in", (a[0] if a else None))
            )

            model(input_ids=ids, use_cache=False)
            for h in (h1, h2, h3):
                h.remove()

            anchor = cap["anchor"]
            h27 = cap["h27"]
            gate_in = cap["gate_in"]
            dev = h27.device                      # 各层可能在不同卡上，统一到 h27 所在卡
            anchor = anchor.to(dev)
            gate_in = gate_in.to(dev)

            # 层输出是 hyper-connection 的四条流拼成的 8192 维，按规格归约回 2048
            def to_hidden(x):
                if x.shape[-1] == HIDDEN * 4:
                    return x.reshape(B, T, 4, HIDDEN).mean(dim=2)   # 四流取均值
                return x.reshape(B, T, -1)

            anchor_h = to_hidden(anchor).float()
            h27_h = h27_h.to(torch.float16) if "h27_h" in dir() else to_hidden(h27).to(torch.float16)
            h27_h = to_hidden(h27).float()

            # 特征 0：特征变化率
            a_ = anchor_h
            b_ = h27_h
            ratio = (b_ - a_).norm(dim=-1) / a_.norm(dim=-1).clamp_min(1e-6)

            # 特征 1：路由熵（对 256 个专家做 softmax 后取熵，再按 log(256) 归一化）
            gi = gate_in.reshape(-1, gate.weight.shape[1])
            logits = torch.nn.functional.linear(gi, gate.weight.to(dev))
            p = logits.float().softmax(-1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(-1) / torch.log(
                torch.tensor(float(p.size(-1)), device=p.device))
            ent = ent.reshape(B, T)

            # 特征 2 / 3
            smask = struct_mask(tok, ids).to(ratio.device)
            tool_err = torch.zeros_like(ratio)

            stats = torch.stack([ratio, ent, smask, tool_err], dim=-1).to(torch.float16)
            M_k = torch.zeros(B, MEM_SLOTS, MEM_DIM, dtype=torch.float16, device=ids.device)
            Z_hist = torch.zeros(B, HIST, MEM_DIM, dtype=torch.float16, device=ids.device)

            print(f"\n--- prompt #{pi} (T={T}, 原文={len(text)} 字符) ---")
            print(f"  h27    {tuple(h27_h.shape)}          {h27_h.dtype}")
            torch.save({"h27": h27_h[0].cpu(), "stats": stats[0].cpu(),
                        "M_k": M_k[0].cpu(), "Z_hist": Z_hist[0].cpu()},
                       rf"C:\AI\qwen4-loop-adapter\feat_sample_{pi}.pt")
            print(f"  stats  {tuple(stats.shape)}          {stats.dtype}")
            print(f"  M_k    {tuple(M_k.shape)}            {M_k.dtype}")
            print(f"  Z_hist {tuple(Z_hist.shape)}        {Z_hist.dtype}")
            r = stats[0, :, 0].float()
            e = stats[0, :, 1].float()
            s = stats[0, :, 2].float()
            print(f"  变化率 : min={r.min():.3f} mean={r.mean():.3f} max={r.max():.3f}")
            print(f"  路由熵 : min={e.min():.3f} mean={e.mean():.3f} max={e.max():.3f}")
            print(f"  结构掩码: 1 的个数={(s == 1).sum().item()}, -1 的个数={(s == -1).sum().item()}")
            print(f"  h27 数值: 均值={h27_h.float().mean():.4f} 标准差={h27_h.float().std():.4f} "
                  f"NaN={bool(torch.isnan(h27_h).any())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
