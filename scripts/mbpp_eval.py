"""
MBPP 执行式评测：生成代码 → 抽取 → 子进程跑断言 → 判分。

判分完全客观（跑测试），不依赖任何正则匹配答案。
支持 --use-pass2 走 Pass-2 适配器。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, r"C:\AI\qwen4-loop-adapter")
from loop_probe import build  # noqa: E402
from train_pass2 import PASS2, mount, NormGain  # noqa: E402
from gsm8k_gen import cache_snapshot, cache_restore  # noqa: E402

MBPP = r"C:\AI\qwen4-loop-adapter\corpus\code\mbpp_sanitized.json"

SHOTS = [
    ("Write a function to find the shared elements from the given two lists.",
     "def similar_elements(test_tup1, test_tup2):\n"
     "    return tuple(set(test_tup1) & set(test_tup2))"),
    ("Write a python function to identify non-prime numbers.",
     "def is_not_prime(n):\n"
     "    if n <= 1:\n"
     "        return True\n"
     "    for i in range(2, int(n ** 0.5) + 1):\n"
     "        if n % i == 0:\n"
     "            return True\n"
     "    return False"),
    ("Write a function to find the list of tuples from the given list of lists.",
     "def list_tuple(lst):\n"
     "    return tuple(tuple(x) for x in lst)"),
]


def build_prompt(task: str, sig: str = "") -> str:
    """3-shot + 任务描述 + 目标函数签名（让模型只补函数体）。"""
    parts = []
    for q, a in SHOTS:
        parts.append(f'"""\n{q}\n"""\n{a}\n\n')
    parts.append(f'"""\n{task}\n"""\n')
    if sig:
        parts.append(sig + "\n")
    return "".join(parts)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    i = text.find("def ")
    body = text[i:] if i >= 0 else text
    # 模型答完会继续抄 few-shot 示例，遇到下一个 """ 就截断
    j = body.find('"""')
    if j > 0:
        body = body[:j]
    return body


def run_tests(code: str, item: dict, timeout=6) -> bool:
    body = "\n".join(item.get("test_imports", []))
    body += "\n" + code + "\n\n"
    for t in item.get("test_list", []):
        body += t + "\n"
    fd, path = tempfile.mkstemp(suffix=".py")
    os.close(fd)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=260, dest="max_new")
    ap.add_argument("--use-pass2", action="store_true", dest="use_pass2")
    ap.add_argument("--adapter", type=str, default=r"C:\AI\qwen4-loop-adapter\pass2_step40.pt")
    ap.add_argument("--ratio", type=float, default=0.45)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--ple-real", action="store_true", dest="ple_real", default=True)
    args = ap.parse_args()

    model, tok = build(args)
    for p in model.parameters():
        p.requires_grad_(False)

    if args.use_pass2:
        mount(model, 16, 32, 0.0)
        sd = torch.load(args.adapter, map_location="cpu")
        own = dict(model.named_parameters())
        for n, v in sd["lora"].items():
            if n in own and own[n].shape == v.shape:
                own[n].data.copy_(v.to(own[n].device, own[n].dtype))
        gains = [m for m in model.modules() if isinstance(m, NormGain)]
        for m, v in zip(gains, sd["gain"]):
            if m.dgamma is not None and m.dgamma.shape == v.shape:
                m.dgamma.data.copy_(v.to(m.dgamma.device, m.dgamma.dtype))
        print("Pass-2 适配器已加载", flush=True)

    data = json.load(open(MBPP, encoding="utf-8"))
    data = data[args.offset: args.offset + args.n]
    print(f"题目 {len(data)} 道  模式={'Pass-2' if args.use_pass2 else 'Pass-1'}", flush=True)
    eos = tok.eos_token_id

    def generate(prompt):
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
        if ids.shape[1] > 1200:
            ids = ids[:, -1200:]
        kv, cur, out_txt = None, ids, []
        for _ in range(args.max_new):
            PASS2[0] = False
            snap = cache_snapshot(kv) if (args.use_pass2 and kv is not None) else None
            with torch.no_grad():
                o1 = model(input_ids=cur, past_key_values=kv, use_cache=True)
            nxt = int(o1.logits[0, -1].argmax())
            if nxt == eos:
                break
            if not args.use_pass2 or snap is None:
                kv = o1.past_key_values
            else:
                kv1 = o1.past_key_values
                snap_clean = cache_snapshot(kv1)
                cache_restore(kv1, snap)
                PASS2[0] = True
                with torch.no_grad():
                    o2 = model(input_ids=cur, past_key_values=kv1, use_cache=True)
                PASS2[0] = False
                nxt = int(o2.logits[0, -1].argmax())
                cache_restore(kv1, snap_clean)
                kv = kv1
                del snap_clean
                torch.cuda.empty_cache()
            del snap
            out_txt.append(nxt)
            cur = torch.tensor([[nxt]], device="cuda:0")
            # 函数写完、开始抄下一个示例时停止
            tail = tok.decode(out_txt[-6:], skip_special_tokens=True)
            if '"""' in tail:
                break
        return tok.decode(out_txt, skip_special_tokens=True)

    ok = 0
    t0 = time.time()
    for i, it in enumerate(data):
        m = re.search(r"def \w+\([^)]*\):", it["code"])
        sig = m.group(0) if m else ""
        text = generate(build_prompt(it["prompt"], sig))
        body = extract_code(text)
        # 模型只补函数体，前面拼回签名
        code = (sig + "\n" + body) if sig and not body.lstrip().startswith("def ") else body
        passed = run_tests(code, it)
        ok += int(passed)
        print(f"  [{i+1}/{len(data)}] task{it['task_id']} {'PASS' if passed else 'fail'} "
              f"({ok}/{i+1} = {ok/(i+1):.0%})  {time.time()-t0:.0f}s", flush=True)

    print(f"\n===== MBPP（{len(data)} 题，{'Pass-2' if args.use_pass2 else 'Pass-1'}）=====")
    print(f"pass@1 = {ok/len(data):.1%} ({ok}/{len(data)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
