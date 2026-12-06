"""
GSM8K 生成式实测：T=1 vs T=2（greedy，温度 0）。

解码时每个 token 需要两遍前向（无桥 / 带桥）。为了两遍看到完全相同的缓存起点，
这里不用框架的 crop（对线性注意力层不可靠），而是**按层类型手动快照/还原**：

    DynamicCompressedLayer : keys / values 直接 clone 与 copy_
    LinearAttentionLayer   : conv_states / recurrent_states 为固定大小，clone 后 copy_

这样 Pass-2 的起点与 Pass-1 严格一致，结果才可信。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402

CORE, HIDDEN, NS = 12, 2048, 4
R = 32
GSM = r"C:\AI\qwen4-loop-adapter\corpus\gsm8k_test.jsonl"

TENSOR_FIELDS = ("keys", "values", "cumulative_length_linear")
DICT_FIELDS = ("conv_states", "recurrent_states", "compressed_states", "compression_tails")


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


def cache_snapshot(kv):
    snap = []
    for L in kv.layers:
        d = {}
        for f in TENSOR_FIELDS:
            v = getattr(L, f, None)
            if torch.is_tensor(v):
                d[f] = v.clone()
        for f in DICT_FIELDS:
            v = getattr(L, f, None)
            if isinstance(v, dict):
                d[f] = {k: (t.clone() if torch.is_tensor(t) else t) for k, t in v.items()}
        snap.append(d)
    return snap


def cache_restore(kv, snap):
    for L, d in zip(kv.layers, snap):
        for f, v in d.items():
            cur = getattr(L, f, None)
            if isinstance(v, dict):
                if not isinstance(cur, dict):
                    setattr(L, f, {})
                    cur = getattr(L, f)
                for k, t in v.items():
                    if k in cur and torch.is_tensor(cur[k]) and cur[k].shape == t.shape:
                        cur[k].copy_(t)
                    else:
                        cur[k] = t
            elif torch.is_tensor(v):
                if torch.is_tensor(cur) and cur.shape == v.shape:
                    cur.copy_(v)
                else:
                    setattr(L, f, v)


FEWSHOT = """Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
A: There are 15 trees originally. After planting there are 21 trees. So the workers planted 21 - 15 = 6 trees. The answer is 6.

Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
A: There are 3 cars initially. 2 more arrive. So there are 3 + 2 = 5 cars. The answer is 5.

Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
A: Together they had 32 + 42 = 74 chocolates. They ate 35. So 74 - 35 = 39 remain. The answer is 39.

Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
A: Jason started with 20 and ended with 12. So he gave 20 - 12 = 8 lollipops. The answer is 8.

"""


def gold_of(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")


def extract_num(text: str):
    """优先取 'The answer is X' 里的 X；否则退化为最后一个数字。"""
    t = text.replace(",", "")
    m = re.search(r"[Aa]nswer\s+is[:\s]*(-?\d[\d.]*)", t)
    if m:
        return m.group(1).rstrip(".")
    nums = re.findall(r"-?\d[\d]*\.?\d*", t)
    return nums[-1].rstrip(".") if nums else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=512, dest="max_new")
    ap.add_argument("--only-t1", action="store_true", dest="only_t1")
    ap.add_argument("--no-lora", action="store_true", dest="no_lora")
    ap.add_argument("--bridge", type=str, default=r"C:\AI\qwen4-loop-adapter\bridge_general.pt")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--readonly-cache", action="store_true", dest="readonly", default=True)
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
    if not args.no_lora:
        set_peft_model_state_dict(model, load_file(r"C:\AI\qwen4-loop-adapter\lora_pass2b\adapter_model.safetensors"))
    else:
        # 零初始化 LoRA B 层，等价于关闭 LoRA
        from safetensors.torch import load_file as _lf
        sd = _lf(r"C:\AI\qwen4-loop-adapter\lora_pass2b\adapter_model.safetensors")
        zeroed = {k: (torch.zeros_like(v) if "lora_B" in k else v) for k, v in sd.items()}
        set_peft_model_state_dict(model, zeroed)
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.get_base_model().model.language_model

    bridge = EntryBridge().to("cuda:0")
    bridge.load_state_dict(torch.load(args.bridge))
    bridge.eval()

    items = [json.loads(l) for l in open(GSM, encoding="utf-8") if l.strip()]
    items = items[args.offset: args.offset + args.n]
    print(f"题目 {len(items)} 道，最多生成 {args.max_new} token", flush=True)
    eos = tok.eos_token_id

    def generate(prompt, use_bridge):
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
        if ids.shape[1] > 900:
            ids = ids[:, -900:]
        kv, cur, out_txt = None, ids, []
        for _ in range(args.max_new):
            cap = {}
            hs = [lm.layers[CORE].register_forward_pre_hook(
                      lambda m, a, c=cap: c.__setitem__("h12", a[0])),
                  lm.layers[27].register_forward_hook(
                      lambda m, i2, o, c=cap: c.__setitem__("h27", o if torch.is_tensor(o) else o[0]))]
            snap = cache_snapshot(kv) if (use_bridge and kv is not None) else None

            with torch.no_grad():
                o1 = model(input_ids=cur, past_key_values=kv, use_cache=True)
            for h in hs:
                h.remove()
            nxt1 = int(o1.logits[0, -1].argmax())
            if nxt1 == eos:                       # EOS 兜底：第一遍想停就停
                break

            if not use_bridge or snap is None:
                kv = o1.past_key_values
                nxt = nxt1
            else:
                kv1 = o1.past_key_values
                snap_clean = cache_snapshot(kv1) if args.readonly else None   # 含当前 token 的干净态
                cache_restore(kv1, snap)          # 严格回退到加当前 token 之前
                h12v = cap["h12"].detach()
                delta = bridge(h12v, cap["h27"].detach()) - h12v
                hold = {"x": h12v + args.alpha * delta}

                def pre(m, a, k, hd=hold):
                    return (hd["x"].to(a[0].device, a[0].dtype),) + tuple(a[1:]), k

                hp = lm.layers[CORE].register_forward_pre_hook(pre, with_kwargs=True)
                with torch.no_grad():
                    o2 = model(input_ids=cur, past_key_values=kv1, use_cache=True)
                hp.remove()
                nxt = int(o2.logits[0, -1].argmax())
                if args.readonly and snap_clean is not None:
                    cache_restore(kv1, snap_clean)   # 丢弃 Pass-2 的污染，保留 Pass-1 干净态
                    kv = kv1
                else:
                    kv = o2.past_key_values
                del snap_clean
                torch.cuda.empty_cache()

            del snap
            out_txt.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda:0")
            # 答案出现就提前停止，省掉后面的自问自答
            tail = tok.decode(out_txt[-8:], skip_special_tokens=True)
            if re.search(r"[Aa]nswer\s+is[:\s]*-?\d[\d.]*\s*\.", tail):
                break
        return tok.decode(out_txt, skip_special_tokens=True)

    r1, r2 = [], []
    t0 = time.time()
    for i, it in enumerate(items):
        gold = gold_of(it["answer"])
        prompt = FEWSHOT + f"Q: {it['question']}\nA:"
        g1 = generate(prompt, False)
        g2 = generate(prompt, True) if not args.only_t1 else ""
        n1, n2 = extract_num(g1), extract_num(g2)
        def same(a, b):
            try:
                return abs(float(a) - float(b)) < 1e-6
            except (TypeError, ValueError):
                return False
        ok1 = same(n1, gold)
        ok2 = same(n2, gold)
        r1.append(int(ok1)); r2.append(int(ok2))
        print(f"  [{i+1}/{len(items)}] gold={gold}  T1={n1}({'Y' if ok1 else 'N'})  "
              f"T2={n2}({'Y' if ok2 else 'N'})  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n===== GSM8K（{len(items)} 题）=====")
    print(f"T=1 : {np.mean(r1):.1%} ({sum(r1)}/{len(items)})")
    print(f"T=2 : {np.mean(r2):.1%} ({sum(r2)}/{len(items)})")
    print(f"T1对T2错: {sum(1 for a,b in zip(r1,r2) if a and not b)}")
    print(f"T1错T2对: {sum(1 for a,b in zip(r1,r2) if not a and b)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
