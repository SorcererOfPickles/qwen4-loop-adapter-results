"""
把混合精度基座装成可训练模型，实测前向 / 反向 / 显存峰值。

关键设计（每条都踩过坑）：
  * 不用 device_map="auto"：accelerate 的钩子和后续 Pass-2 手动重入冲突。
  * 专家保留 NF4 打包张量，forward 时按命中专家 dequant（已验证可行）。
  * PLE 的 n-gram 查表先用 ZeroNGram 占位（int8 版后续再接）。
  * 切分按显存比例 0.32，4070 段必须削薄，否则前向激活会撑爆。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import bitsandbytes as bnb  # noqa: E402
import bitsandbytes.functional as BF  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from accelerate import init_empty_weights  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, Qwen4MoeForConditionalGeneration  # noqa: E402

MIXED = r"C:\AI\models\Qwen4-35B-A3B-mixed4bit"
BF16 = r"C:\AI\models\Qwen4-35B-A3B-BF16"

# V100 是 sm_70，PyTorch 的 flash / mem-efficient 注意力内核只支持 Ampere+，
# 在它上面会报 "cutlassF: no kernel found to launch"，必须退回 math 后端。
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)


class PackedExperts(nn.Module):
    """256 个专家以 NF4 打包形式驻留，forward 时逐个反量化。"""

    def __init__(self, cfg, blocks: dict, act_fn):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.blocks = blocks          # {"gu": {...}, "dn": {...}}
        self.act_fn = act_fn

    def to_device(self, dev):
        for blk in self.blocks.values():
            for k, v in list(blk.items()):
                if torch.is_tensor(v):
                    blk[k] = v.to(dev)
        return self

    def _mm(self, x: torch.Tensor, tag: str, i: int) -> torch.Tensor:
        """用 bnb 的 fused 4-bit 矩阵乘，不把权重反量化成 bf16（省显存关键）。"""
        b = self.blocks[tag]
        st = BF.QuantState.from_dict(
            {
                "absmax": b["absmax"][i],
                "quant_map": b["quant_map"],
                "nested_absmax": b["nested_absmax"][i],
                "nested_quant_map": b["nested_quant_map"],
                "quant_state.bitsandbytes__nf4": b["meta"],
            },
            device=b["packed"].device,
        )
        out_f, in_f = int(b["shape"][1]), int(b["shape"][2])
        q = b["packed"][i].reshape(out_f, in_f // 2)
        out = bnb.matmul_4bit(x.contiguous(), q, st)
        return out.to(x.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            mask = mask.permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = e[0]
            if int(e) == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            if tok.numel() == 0:          # 空专家会让 bnb 的 cutlass kernel 直接报错
                continue
            cur = hidden_states[tok]
            gate, up = self._mm(cur, "gu", int(e)).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = self._mm(cur, "dn", int(e))
            cur = cur * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, cur.to(final.dtype))
        return final


class Int8NGram(nn.Module):
    """把 PLE 的 n-gram 表以 int8 常驻内存，查表后按块 scale 还原成 bf16。

    表的形状是 (padded_vocab, vec)，磁盘上按 1024 个元素一块存 scale，
    所以第 r 行落在第 r*vec//1024 块里。
    """

    def __init__(self, shards, vec: int, block: int = 1024):
        super().__init__()
        self.vec = vec
        self.per_block = block // vec
        self.shards = shards          # list of (q2d int8, scale f32, rows)
        self.offsets = []
        acc = 0
        for _, _, rows in shards:
            self.offsets.append(acc)
            acc += rows
        self.rows = acc
        self._w = shards[0][0]        # 只为让调用方拿到 .weight.device

    @property
    def weight(self):
        return self._w

    def rows_of(self, shard_idx: int) -> int:
        return self.shards[shard_idx][2]

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        out = torch.empty(len(flat), self.vec, dtype=torch.bfloat16)
        cache = {}
        for n, r in enumerate(flat):
            si = 0
            for k in range(len(self.offsets) - 1, -1, -1):
                if r >= self.offsets[k]:
                    si = k
                    break
            local = r - self.offsets[si]
            blk = local // self.per_block
            sub = local % self.per_block
            q, sc, _ = self.shards[si]
            row = q[blk, sub * self.vec:(sub + 1) * self.vec].float() * sc[blk]
            out[n] = row.to(torch.bfloat16)
        return out.reshape(*ids.shape, self.vec)


def load_ngram_int8(T: dict, root: str) -> Int8NGram:
    """按 shard 序号拼回整张 n-gram 表（int8，常驻内存）。"""
    idx = sorted({int(k.split(".shard_")[1].split(".")[0]) for k in T if ".ngram_embedding.shard_" in k})
    probe = next(k for k in T if ".ngram_embedding.shard_" in k and k.endswith(".weight_int8"))
    prefix = probe.rsplit(".shard_", 1)[0]
    shards, vec = [], None
    for i in idx:
        base = f"{prefix}.shard_{i}"
        qn, sn, on = base + ".weight_int8", base + ".weight_int8_scale", base + ".weight_orig_shape"
        part = T[qn]["part"]
        with safe_open(os.path.join(root, f"part-{part:02d}.safetensors"), framework="pt", device="cpu") as f:
            q = f.get_tensor(qn)
        with safe_open(os.path.join(root, f"part-{T[sn]['part']:02d}.safetensors"), framework="pt", device="cpu") as f:
            sc = f.get_tensor(sn)
        with safe_open(os.path.join(root, f"part-{T[on]['part']:02d}.safetensors"), framework="pt", device="cpu") as f:
            shape = f.get_tensor(on).tolist()
        vec = shape[1]
        shards.append((q, sc, shape[0]))
    return Int8NGram(shards, vec)


class ZeroNGram(nn.Module):
    """PLE n-gram 查表的占位实现（输出全零，只为跑通数据流）。"""

    def __init__(self, out_dim: int):
        super().__init__()
        self.out_dim = out_dim

    def forward(self, input_ids, cache=None, **kwargs):
        b, s = input_ids.shape
        return torch.zeros(b, s, self.out_dim, dtype=torch.bfloat16, device=input_ids.device)


def read_blocks(root: str, T: dict, prefix: str) -> dict:
    out, cache = {}, {}
    for name, meta in T.items():
        if not name.startswith(prefix):
            continue
        fn = f"part-{meta['part']:02d}.safetensors"
        if fn not in cache:
            cache[fn] = safe_open(os.path.join(root, fn), framework="pt", device="cpu")
        out[name] = cache[fn].get_tensor(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--dispatch", action="store_true")
    ap.add_argument("--ple-real", action="store_true", dest="ple_real")
    ap.add_argument("--ratio", type=float, default=0.32, help="给 cuda:0 的层比例")
    args = ap.parse_args()
    t0 = time.time()

    man = json.load(open(os.path.join(MIXED, "manifest.json"), encoding="utf-8"))
    T = man["tensors"]

    # 双卡时 attention_mask 由主循环在 cuda:0 生成，却要参与 cuda:1 层的计算。
    # 直接给库函数打补丁，把 mask 迁到 hidden_states 所在卡（无 padding 时就是恒等）。
    import transformers.models.qwen4_moe.modeling_qwen4_moe as _M

    _orig_apply_mask = _M.apply_mask_to_padding_states

    def _apply_mask_patched(hidden_states, attention_mask):
        if attention_mask is not None and attention_mask.device != hidden_states.device:
            attention_mask = attention_mask.to(hidden_states.device)
        return _orig_apply_mask(hidden_states, attention_mask)

    _M.apply_mask_to_padding_states = _apply_mask_patched
    cfg = AutoConfig.from_pretrained(BF16)
    cfg.text_config.num_hidden_layers = args.layers
    tcfg = cfg.text_config
    print(f"层数={args.layers} hidden={tcfg.hidden_size} experts={tcfg.num_experts}", flush=True)

    with init_empty_weights():
        model = Qwen4MoeForConditionalGeneration(cfg)
    if hasattr(model.model, "visual"):
        delattr(model.model, "visual")
    # 梯度检查点的重算与自定义专家的数据相关分支不兼容（tensor 数对不上），
    # 这里关掉；基座冻结后反向的显存开销本来就小。
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    gc.collect()

    state, cache = {}, {}
    for name, meta in T.items():
        if "experts_" in name or "weight_int8" in name or "orig_shape" in name:
            continue
        if "ngram_embedding" in name:
            continue
        if ".layers." in name:
            try:
                if int(name.split(".layers.")[1].split(".")[0]) >= args.layers:
                    continue
            except (IndexError, ValueError):
                pass
        fn = f"part-{meta['part']:02d}.safetensors"
        if fn not in cache:
            cache[fn] = safe_open(os.path.join(MIXED, fn), framework="pt", device="cpu")
        state[name] = cache[fn].get_tensor(name)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    print(f"灌入 {len(state)} 个 keep 张量，missing={len(missing)}", flush=True)
    del state, cache
    gc.collect()

    lm = model.model.language_model
    dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
    split = args.layers if args.single else max(1, round(args.layers * args.ratio))
    act_fn = nn.SiLU()
    for i in range(args.layers):
        pref = f"model.language_model.layers.{i}.mlp.experts."
        blk = read_blocks(MIXED, T, pref)
        if not blk:
            continue
        gu = {k[len(pref + "experts_gu_"):]: v for k, v in blk.items() if k.startswith(pref + "experts_gu_")}
        dn = {k[len(pref + "experts_dn_"):]: v for k, v in blk.items() if k.startswith(pref + "experts_dn_")}
        exp = PackedExperts(tcfg, {"gu": gu, "dn": dn}, act_fn)
        exp.to_device(dev0 if i < split else dev1)
        lm.layers[i].mlp.experts = exp
        del blk, gu, dn
        gc.collect()
    print(f"专家上卡完成（cuda:0 前 {split} 层）", flush=True)

    for i in range(args.layers):
        ple = getattr(lm.layers[i], "ple", None)
        if ple is not None:
            emb = ple.ple_embedding
            for _attr in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                _t = getattr(emb, _attr, None)
                if _t is not None and torch.is_tensor(_t) and _t.is_floating_point():
                    setattr(emb, _attr, _t.long())
            if getattr(args, "ple_real", False):
                from ple_int8 import load_ngram_int8 as _load_ple

                ple.ple_embedding.ngram_embedding = _load_ple(T, MIXED)
                print(f"  layer {i} PLE 接上真实 int8 n-gram 表（memmap）", flush=True)
            else:
                ple.ple_embedding = ZeroNGram(emb.ngram_embedding.embedding_dim * emb.ngram_heads)
                print(f"  layer {i} PLE 用 ZeroNGram 占位", flush=True)

    for i in range(args.layers):
        lm.layers[i].to(dev0 if i < split else dev1)

    # 层间跨卡没有任何钩子做设备转换。这里在「类」层面覆盖 __call__，
    # 因为梯度检查点包装会绕过实例上的 forward 属性。
    _LayerCls = type(lm.layers[0])
    if not getattr(_LayerCls, "_dev_cast_patched", False):
        _orig_call = _LayerCls.__call__

        def _call(self, *a, **kw):
            d = next((p.device for p in self.parameters() if p.device.type != "meta"), None)
            if d is not None:
                a = tuple(t.to(d) if torch.is_tensor(t) else t for t in a)
                kw = {k: (v.to(d) if torch.is_tensor(v) else v) for k, v in kw.items()}
            return _orig_call(self, *a, **kw)

        _LayerCls.__call__ = _call
        _LayerCls._dev_cast_patched = True
    print("层间设备转换已注入（类级 __call__）", flush=True)
    seen = set()
    for owner in (model.model, lm):
        emb = getattr(owner, "embed_tokens", None)
        if emb is not None and id(emb) not in seen:
            seen.add(id(emb))
            emb.to(dev0)
    for nm in ("norm", "final_norm", "model_norm"):
        mod = getattr(lm, nm, None)
        if mod is not None:
            mod.to(dev1)
            break
    model.lm_head.to(dev1 if not args.single else dev0)

    # hyper-connection 的 mixer 是全模型共享的单实例，不可能同时待在两张卡上。
    # 给它套一层：把输入搬到它所在的卡，算完再搬回来。
    mixer = getattr(lm, "hyper_connection_mixer", None)
    if mixer is not None and not args.single:
        orig_fwd = mixer.forward

        def _mdev():
            for p in mixer.parameters():
                if p.device.type != "meta":
                    return p.device
            return torch.device("cpu")

        def _wrapped(*a, **kw):
            md = _mdev()
            in_dev = next((t.device for t in a if torch.is_tensor(t)), md)
            a = tuple(t.to(md) if torch.is_tensor(t) else t for t in a)
            kw = {k: (v.to(md) if torch.is_tensor(v) else v) for k, v in kw.items()}
            out = orig_fwd(*a, **kw)
            if isinstance(out, torch.Tensor):
                return out.to(in_dev)
            if isinstance(out, (tuple, list)):
                return type(out)(o.to(in_dev) if torch.is_tensor(o) else o for o in out)
            return out

        mixer.forward = _wrapped
        print(f"hyper_connection_mixer 套了设备自适应包装（当前 {_mdev()}）", flush=True)

    target = dev0 if args.single else dev1
    stray, sbytes = 0, 0
    for p in model.parameters():
        if p.device.type == "cpu":
            sbytes += p.numel() * p.element_size()
            p.data = p.data.to(target)
            stray += 1
    for b in model.buffers():
        if b.device.type == "cpu" and b.is_floating_point():
            b.data = b.data.to(target)
    torch.cuda.synchronize()
    print(f"游离参数 {stray} 个 ({sbytes/1024**3:.2f} GiB) -> {target}", flush=True)

    # 兜底扫描会把部分层的参数搬到 target，使该层横跨两卡；按层再对齐一次即可
    for _i in range(args.layers):
        lm.layers[_i].to(dev0 if _i < split else dev1)
    torch.cuda.synchronize()
    for d in (0, 1):
        print(f"  cuda:{d} 静态占用 {torch.cuda.memory_allocated(d)/1024**3:.2f} GiB", flush=True)

    vocab = tcfg.vocab_size
    # 用 accelerate 官方派发器接管跨卡搬运（它会处理 mask / conv_state 等一切张量）
    if getattr(args, "dispatch", False):
        from accelerate import dispatch_model

        dm = {f"model.language_model.layers.{i}": (0 if i < split else 1) for i in range(args.layers)}
        dm["model.language_model.embed_tokens"] = 0
        dm["lm_head"] = 1
        # 自动补齐未覆盖的顶层模块（hyper_connection_mixer 等）
        for _n, _ in model.named_parameters():
            if any(_n == k or _n.startswith(k + ".") for k in dm):
                continue
            dm[".".join(_n.split(".")[:3])] = 1
        model = dispatch_model(model, device_map=dm, force_hooks=True)
        # 专家的打包张量存在普通 dict 里，dispatch 的钩子搬不动它们；
        # 按层最终落点再对齐一次，否则层在 A 卡、权重在 B 卡，bnb 直接 cutlass 报错。
        for _i in range(args.layers):
            _lay = model.model.language_model.layers[_i]
            _d = next((p.device for p in _lay.parameters() if p.device.type != "meta"), None)
            _exp = getattr(getattr(_lay, "mlp", None), "experts", None)
            if _d is not None and isinstance(_exp, PackedExperts):
                _exp.to_device(_d)
        print("已用 accelerate.dispatch_model 接管跨卡（专家张量已按层对齐）", flush=True)
    ids = torch.randint(100, vocab - 100, (1, args.seq), device=dev0)
    t1 = time.time()
    out = model(input_ids=ids, use_cache=False)
    torch.cuda.synchronize()
    print(f"前向 {time.time()-t1:.1f}s logits={tuple(out.logits.shape)}", flush=True)
    for d in (0, 1):
        print(f"  cuda:{d} 前向后 {torch.cuda.memory_allocated(d)/1024**3:.2f} GiB", flush=True)

    if args.train:
        # LoRA 的前提：基座全部冻结。不冻结的话反向要为 20 GiB 参数分配梯度，必 OOM。
        for _p in model.parameters():
            _p.requires_grad_(False)
        scale = torch.nn.Parameter(torch.ones((), device=dev0, dtype=torch.float32))
        t2 = time.time()
        logits = out.logits.float() * scale
        tgt = torch.randint(0, vocab, (logits.size(0) * logits.size(1),), device=logits.device)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), tgt)
        loss.backward()
        torch.cuda.synchronize()
        print(f"反向 {time.time()-t2:.1f}s loss={loss.item():.4f} "
              f"可训练参数 grad={scale.grad.item():.4f}", flush=True)

    for d in (0, 1):
        print(f"  cuda:{d} 峰值 {torch.cuda.max_memory_allocated(d)/1024**3:.2f} GiB")
    print(f"总用时 {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
