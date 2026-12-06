"""
残差判官：score = w_ent·entropy + delta_head(h27, stats)

训练目标改成直接对齐闭环收益：
    Huber 回归    预测 delta_v
    Pairwise 排序 让 score 的顺序与真实 ΔV 一致
输出层零初始化，保证起点严格等于纯熵基线。

评估用「20% 预算下捕获的 ΔV 占比」，与纯熵排序在同一切分上对比。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN, NSTAT = 2048, 26
ENT_COL = HIDDEN + 17          # stats 里词表熵那一列
MARGIN_COL = HIDDEN + 16


class SidecarDelta(nn.Module):
    def __init__(self, d=512, nlayer=2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(HIDDEN + NSTAT, d), nn.GELU(), nn.LayerNorm(d))
        self.body = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            for _ in range(nlayer)
        ])
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)          # 零初始化：开局 delta=0
        self.w_ent = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        h = self.proj(x)
        for b in self.body:
            h = h + b(h)
        delta = self.head(h).squeeze(-1)
        ent = x[:, ENT_COL]
        return self.w_ent * ent + delta, delta


def main() -> int:
    X, D, G = torch.load(r"C:\AI\qwen4-loop-adapter\dv_dataset_g.pt")
    print(f"数据 {tuple(X.shape)}  ΔV 均值 {D.mean():.4f}")

    # 按文件分组切分，杜绝同文件片段泄漏
    ng = int(G.max()) + 1
    rng = np.random.RandomState(0)
    vg = set(rng.permutation(ng)[: max(2, ng // 5)].tolist())
    is_val = torch.tensor([int(x) in vg for x in G.tolist()])
    tr = is_val.nonzero().squeeze(-1).numpy()
    va = (~is_val).nonzero().squeeze(-1).numpy()
    print(f'分组切分：{ng} 组，验证 {len(va)} token')

    mu = X[tr].mean(0)
    sd = X[tr].std(0).clamp_min(1e-6)
    Xn = (X - mu) / sd

    dev = "cuda:0"
    Xtr, Dtr = Xn[tr].to(dev), D[tr].to(dev)
    Xva, Dva = Xn[va].to(dev), D[va].to(dev)

    model = SidecarDelta().to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"参数量 {nparam:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    bs = 512
    for ep in range(8):
        model.train()
        idx = torch.randperm(len(Dtr), device=dev)
        tot = 0.0
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            score, delta = model(Xtr[b])
            loss_h = F.huber_loss(delta, Dtr[b], delta=0.5)

            # pairwise：同一批内随机配对，要求 ΔV 大的分数也大
            p1, p2 = torch.randperm(len(b), device=dev), torch.randperm(len(b), device=dev)
            dv_diff = Dtr[b][p1] - Dtr[b][p2]
            s_diff = score[p1] - score[p2]
            pair = torch.tanh(dv_diff / 0.3)          # 收益差越大，权重越高
            loss_r = -(F.logsigmoid(s_diff) * pair.clamp_min(0)).mean()

            loss = loss_h + 0.5 * loss_r
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        # 评估
        model.eval()
        with torch.no_grad():
            score, delta = model(Xva)
        k = int(len(Dva) * 0.20)
        top = score.topk(k).indices
        cap_share = Dva[top].sum() / Dva.clamp_min(0).sum()

        ent_only = Xva[:, ENT_COL]
        top_e = ent_only.topk(k).indices
        cap_ent = Dva[top_e].sum() / Dva.clamp_min(0).sum()

        print(f"  ep{ep+1} loss={tot/max(1,len(idx)//bs):.4f} "
              f"残差覆盖={cap_share:.3f} 纯熵覆盖={cap_ent:.3f} "
              f"w_ent={model.w_ent.item():.3f}", flush=True)

    print("\n===== 最终对比（20% 预算）=====")
    with torch.no_grad():
        score, _ = model(Xva)
    k = int(len(Dva) * 0.20)
    for name, s in (("纯熵", Xva[:, ENT_COL]), ("margin", Xva[:, MARGIN_COL]), ("残差判官", score)):
        top = s.topk(k).indices
        share = Dva[top].sum() / Dva.clamp_min(0).sum()
        print(f"  {name:<8} 捕获 ΔV 占比 = {share:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
