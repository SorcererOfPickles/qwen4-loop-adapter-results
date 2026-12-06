"""
把 Qwen4-35B-A3B 的 BF16 权重转成「混合精度训练基座」。

产出物（目录 C:\\AI\\models\\Qwen4-35B-A3B-mixed4bit）：

  part-XX.safetensors   按分片存放的张量；命名规则见 manifest.json
  manifest.json         张量表（名字 -> 分片文件 / dtype / shape）+ 格式版本

精度策略：
  * MoE 专家 gate_up_proj / down_proj    -> NF4 4-bit（每专家独立量化）
  * attention / embed / lm_head / norm   -> 保持 bf16
  * vision tower / MTP 头                -> 丢弃（本项目用不到）
  * PLE n-gram 表                        -> int8（每 1024 元素一个 scale），加载时放 CPU

为什么要自己写：bnb 只替换 nn.Linear，而 Qwen4 的专家是两个 3D Parameter，
load_in_4bit 根本碰不到它们（33B 会原样留在 bf16 = 61.5 GiB）。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import bitsandbytes.functional as F
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = r"C:\AI\models\Qwen4-35B-A3B-BF16"
DST = r"C:\AI\models\Qwen4-35B-A3B-mixed4bit"

BLOCKSIZE = 64          # NF4 分块
PLE_BLOCK = 1024        # n-gram 表 int8 分块
SHARD_BYTES = 3 * 1024**3


# --------------------------------------------------------------------------
# 专家：3D 参数 <-> 每专家一组的 NF4 打包数据
# --------------------------------------------------------------------------
def pack_experts(w3d: torch.Tensor) -> dict[str, torch.Tensor]:
    """(E, out, in) -> 堆叠后的 NF4 打包张量与量化状态。"""
    e = w3d.shape[0]
    packed, absmax, nabsmax = [], [], []
    meta = None
    for i in range(e):
        x = w3d[i].to(torch.float32)
        q, st = F.quantize_4bit(x, quant_type="nf4", blocksize=BLOCKSIZE, compress_statistics=True)
        d = st.as_dict(packed=True)
        if meta is None:
            meta = d["quant_state.bitsandbytes__nf4"]
        packed.append(q.reshape(-1))
        absmax.append(d["absmax"])
        nabsmax.append(d["nested_absmax"])
    return {
        "packed": torch.stack(packed),
        "absmax": torch.stack(absmax),
        "nested_absmax": torch.stack(nabsmax),
        "quant_map": d["quant_map"],
        "nested_quant_map": d["nested_quant_map"],
        "meta": meta,
    }


def unpack_expert(p: dict[str, torch.Tensor], idx: int, device="cpu") -> torch.Tensor:
    """从打包数据还原第 idx 个专家的 bf16 权重（训练加载器会用同样逻辑）。"""
    st = F.QuantState.from_dict(
        {
            "absmax": p["absmax"][idx],
            "quant_map": p["quant_map"],
            "nested_absmax": p["nested_absmax"][idx],
            "nested_quant_map": p["nested_quant_map"],
            "quant_state.bitsandbytes__nf4": p["meta"],
        },
        device=device,
    )
    out = F.dequantize_4bit(p["packed"][idx].to(device), st)
    return out.to(torch.bfloat16)


# --------------------------------------------------------------------------
# PLE n-gram 表：int8 + 分块 scale
# --------------------------------------------------------------------------
def quantize_int8_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = w.reshape(-1).to(torch.float32)
    pad = (-flat.numel()) % PLE_BLOCK
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.reshape(-1, PLE_BLOCK)
    scale = blocks.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.round(blocks / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def dequantize_int8_blocks(q: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    flat = (q.to(torch.float32) * scale[:, None]).reshape(-1)
    return flat[: shape[0] * shape[1]].reshape(shape).to(torch.bfloat16)


# --------------------------------------------------------------------------
def classify(name: str) -> str:
    if name.startswith("model.visual.") or name.startswith("mtp."):
        return "drop"
    # PLE 的 n-gram 表被切成 128 个分片：...ngram_embedding.shard_7.weight
    if "ngram_embedding" in name:
        return "ple_table"
    if ".mlp.experts.gate_up_proj" in name or ".mlp.experts.down_proj" in name:
        return "experts"
    return "keep"


class Writer:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.buf: dict[str, torch.Tensor] = {}
        self.buf_bytes = 0
        self.shard_idx = 0
        self.manifest: dict[str, Any] = {"parts": {}, "tensors": {}}

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.contiguous().clone()
        self.buf[name] = tensor
        self.buf_bytes += tensor.numel() * tensor.element_size()
        self.manifest["tensors"][name] = {
            "part": self.shard_idx,
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "shape": list(tensor.shape),
        }
        if self.buf_bytes >= SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        fn = f"part-{self.shard_idx:02d}.safetensors"
        save_file(self.buf, os.path.join(self.out_dir, fn), metadata={"format": "pt"})
        self.manifest["parts"][fn] = list(self.buf)
        print(f"    写出 {fn}: {self.buf_bytes/1024**3:.2f} GiB, {len(self.buf)} 张量", flush=True)
        self.buf, self.buf_bytes = {}, 0
        self.shard_idx += 1

    def finish(self) -> None:
        self.flush()
        with open(os.path.join(self.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=1, ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default=DST)
    ap.add_argument("--limit-layers", type=int, default=0, help="只处理前 N 层（调试用）")
    args = ap.parse_args()

    with open(os.path.join(args.src, "model.safetensors.index.json"), encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]

    shards = sorted(set(wmap.values()))
    # 按层分组，便于按层处理与限流调试
    by_shard: dict[str, list[str]] = {s: [] for s in shards}
    for n, s in wmap.items():
        by_shard[s].append(n)

    limit = args.limit_layers
    w = Writer(args.dst)
    t0 = time.time()
    stats = {"keep": 0, "experts": 0, "ple_table": 0, "drop": 0}

    for si, shard in enumerate(shards, 1):
        path = os.path.join(args.src, shard)
        with safe_open(path, framework="pt", device="cpu") as f:
            names = list(f.keys())
            for name in names:
                layer_hit = ".layers." in name
                if layer_hit and limit:
                    try:
                        lid = int(name.split(".layers.")[1].split(".")[0])
                    except (IndexError, ValueError):
                        lid = 0
                    if lid >= limit:
                        continue
                kind = classify(name)
                stats[kind] += 1
                if kind == "drop":
                    continue
                tensor = f.get_tensor(name)

                if kind == "keep":
                    w.add(name, tensor.to(torch.bfloat16))

                elif kind == "ple_table":
                    q, scale = quantize_int8_blocks(tensor)
                    w.add(name.replace(".weight", ".weight_int8"), q)
                    w.add(name.replace(".weight", ".weight_int8_scale"), scale)
                    w.add(name.replace(".weight", ".weight_orig_shape"),
                          torch.tensor(list(tensor.shape), dtype=torch.int64))

                elif kind == "experts":
                    base = name.replace(".gate_up_proj", "").replace(".down_proj", "")
                    tag = "gu" if ".gate_up_proj" in name else "dn"
                    p = pack_experts(tensor)
                    w.add(f"{base}.experts_{tag}_packed", p["packed"])
                    w.add(f"{base}.experts_{tag}_absmax", p["absmax"])
                    w.add(f"{base}.experts_{tag}_nested_absmax", p["nested_absmax"])
                    w.add(f"{base}.experts_{tag}_quant_map", p["quant_map"])
                    w.add(f"{base}.experts_{tag}_nested_quant_map", p["nested_quant_map"])
                    w.add(f"{base}.experts_{tag}_meta", p["meta"])
                    w.add(f"{base}.experts_{tag}_shape",
                          torch.tensor(list(tensor.shape), dtype=torch.int64))

        el = time.time() - t0
        print(f"[{si}/{len(shards)}] {shard} 完成，累计 {el/60:.1f} 分", flush=True)
        if limit and si >= 2:
            break

    w.finish()
    print(f"\n统计: {stats}")
    print(f"总用时 {(time.time()-t0)/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
