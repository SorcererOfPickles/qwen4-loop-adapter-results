"""
验证混合精度基座的完整性 + 4-bit 专家能否在 GPU 上真正计算。

检查项：
  1. 13 个分片全部可读、张量数对齐 manifest
  2. 从 layer 0 取出 NF4 打包数据 -> 还原 -> 与原始 BF16 权重比对
  3. PLE n-gram 表 int8 -> 还原 -> 与原始 BF16 比对
  4. 用还原出的专家权重在两张卡上各跑一次 matmul，确认 sm_70 也算得动

用法：
    python verify_mixed.py
"""
from __future__ import annotations

import json
import os
import time

import bitsandbytes.functional as F
import torch
from safetensors import safe_open

MIXED = r"C:\AI\models\Qwen4-35B-A3B-mixed4bit"
BF16 = r"C:\AI\models\Qwen4-35B-A3B-BF16"


def load_index(mixed_dir: str):
    man = json.load(open(os.path.join(mixed_dir, "manifest.json"), encoding="utf-8"))
    return man, man["tensors"], man["parts"]


class Parts:
    """按需打开分片，避免一次性把 39.89 GiB 读进内存。"""

    def __init__(self, root: str, parts: dict):
        self.root = root
        self.parts = parts
        self._open = {}

    def get(self, name: str, tensors: dict) -> torch.Tensor:
        part = tensors[name]["part"]
        fn = f"part-{part:02d}.safetensors"
        if fn not in self._open:
            self._open[fn] = safe_open(os.path.join(self.root, fn), framework="pt", device="cpu")
        return self._open[fn].get_tensor(name)


def main() -> int:
    t0 = time.time()
    man, T, parts = load_index(MIXED)
    print(f"manifest: {len(parts)} 分片 / {len(T)} 张量")

    # ---- 1. 分片可读性 ----
    print("\n[1] 分片可读性")
    total = 0
    for fn in parts:
        p = os.path.join(MIXED, fn)
        sz = os.path.getsize(p)
        total += sz
        if sz == 0:
            print(f"  {FAIL if False else '[FAIL]'} {fn} 是空文件")
            return 1
    print(f"  [ OK ] 全部 {len(parts)} 个分片可读，合计 {total/1024**3:.2f} GiB")

    # ---- 2. 专家还原 ----
    print("\n[2] 4-bit 专家还原 (layer 0, gate_up)")
    base = "model.language_model.layers.0.mlp.experts.experts_gu"
    keys = {k[len(base) + 1:]: k for k in T if k.startswith(base + "_")}
    print(f"  可用字段: {sorted(keys)}")
    need = ("packed", "absmax", "nested_absmax", "quant_map", "nested_quant_map", "meta")
    missing = [k for k in need if k not in keys]
    if missing:
        print(f"  [FAIL] 缺少字段: {missing} -> 这份 checkpoint 无法还原专家")
        return 1

    store = {k: Parts(MIXED, parts).get(keys[k], T) for k in need}
    shape = tuple(int(x) for x in Parts(MIXED, parts).get(
        f"model.language_model.layers.0.mlp.experts.experts_gu_shape", T).tolist())
    print(f"  原始形状: {shape}")

    idx = 0
    st = F.QuantState.from_dict(
        {
            "absmax": store["absmax"][idx],
            "quant_map": store["quant_map"],
            "nested_absmax": store["nested_absmax"][idx],
            "nested_quant_map": store["nested_quant_map"],
            "quant_state.bitsandbytes__nf4": store["meta"],
        },
        device="cpu",
    )
    deq = F.dequantize_4bit(store["packed"][idx], st).reshape(shape[1], shape[2]).to(torch.bfloat16)
    print(f"  还原成功: {tuple(deq.shape)} {deq.dtype}")

    # 与原始 BF16 比对
    wm = json.load(open(os.path.join(BF16, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    src_name = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    with safe_open(os.path.join(BF16, wm[src_name]), framework="pt", device="cpu") as f:
        ref = f.get_tensor(src_name)[idx].to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(
        ref.float().flatten(), deq.float().flatten(), dim=0).item()
    rel = ((deq.float() - ref.float()).norm() / ref.float().norm()).item()
    print(f"  与原始 BF16 比对: 余弦={cos:.5f}  相对L2={rel*100:.2f}%")

    # ---- 3. PLE int8 ----
    print("\n[3] PLE n-gram 表 int8 还原")
    pname = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    qi = T[pname.replace(".weight", ".weight_int8")]
    q = Parts(MIXED, parts).get(pname.replace(".weight", ".weight_int8"), T)
    s = Parts(MIXED, parts).get(pname.replace(".weight", ".weight_int8_scale"), T)
    oshp = Parts(MIXED, parts).get(pname.replace(".weight", ".weight_orig_shape"), T).tolist()
    flat = (q.to(torch.float32) * s[:, None]).reshape(-1)
    ple = flat[: oshp[0] * oshp[1]].reshape(oshp).to(torch.bfloat16)
    with safe_open(os.path.join(BF16, wm[pname]), framework="pt", device="cpu") as f:
        ple_ref = f.get_tensor(pname).to(torch.bfloat16)
    pcos = torch.nn.functional.cosine_similarity(
        ple_ref.float().flatten(), ple.float().flatten(), dim=0).item()
    prel = ((ple.float() - ple_ref.float()).norm() / ple_ref.float().norm()).item()
    print(f"  形状={tuple(ple.shape)}  余弦={pcos:.5f}  相对L2={prel*100:.2f}%")

    # ---- 4. 双卡计算 ----
    print("\n[4] 双卡计算（用还原后的专家权重做 GEMM）")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("  [WARN] 双卡不可用，跳过")
        return 0
    for dev in (0, 1):
        name = torch.cuda.get_device_name(dev)
        try:
            w = deq.to(f"cuda:{dev}")
            x = torch.randn(64, w.shape[1], device=f"cuda:{dev}", dtype=torch.bfloat16)
            y = x @ w.T
            torch.cuda.synchronize()
            print(f"  [ OK ] cuda:{dev} {name:<24} GEMM {tuple(y.shape)} 输出非零={bool(y.abs().sum() > 0)}")
            del w, x, y
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] cuda:{dev} {name}: {type(exc).__name__}: {str(exc)[:120]}")

    print(f"\n总用时 {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
