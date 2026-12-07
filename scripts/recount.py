import json
from math import comb

path = r"C:\AI\qwen4-loop-adapter\eval_raw.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8")]


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


ok1 = sum(1 for r in rows if same(r["n1"], r["gold"]))
ok2 = sum(1 for r in rows if same(r["n2"], r["gold"]))
n = len(rows)
print("题目 %d" % n)
print("T=1 %.1f%% (%d/%d)" % (100.0 * ok1 / n, ok1, n))
print("T=2 %.1f%% (%d/%d)" % (100.0 * ok2 / n, ok2, n))

fixed = [r for r in rows if not same(r["n1"], r["gold"]) and same(r["n2"], r["gold"])]
broke = [r for r in rows if same(r["n1"], r["gold"]) and not same(r["n2"], r["gold"])]
print("错->对 %d   对->错 %d   净胜 %+d" % (len(fixed), len(broke), len(fixed) - len(broke)))

print("\n改对:")
for r in fixed:
    print("  #%d gold=%s  %s -> %s" % (r["i"], r["gold"], r["n1"], r["n2"]))
print("改错:")
for r in broke:
    print("  #%d gold=%s  %s -> %s" % (r["i"], r["gold"], r["n1"], r["n2"]))

nd = len(fixed) + len(broke)
if nd:
    k = min(len(fixed), len(broke))
    p = min(1.0, 2 * sum(comb(nd, i) for i in range(k + 1)) / (2 ** nd))
    print("\nMcNemar 精确检验: 不一致 %d (好 %d / 坏 %d), 双侧 p = %.3f" % (nd, len(fixed), len(broke), p))
