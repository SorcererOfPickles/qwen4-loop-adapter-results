# Qwen4-35B-A3B Loop Adapter — What Didn't Work

[中文](README.md) · **English**

> A complete record of attempting **adaptive loop depth** on a 56.8B MoE model
> with only **28 GB of VRAM** (RTX 4070 12 GB + Tesla V100 16 GB).
>
> The conclusion is negative. The **measurement traps** may be more useful than the conclusion.

## TL;DR

**Adding a small loop adapter to a frozen Qwen4-35B-A3B does not improve capability. It only sharpens the output distribution.**

- Held-out NLL does drop 10–24%
- Task accuracy gain is **exactly zero** (GSM8K paired, 15 problems: 80.0% vs 80.0%, flips 1:1)
- Inference cost doubles

**Why (mathematically)**: the frozen layers 12–27 are a fixed map `f`. Looping computes `f∘f`.
Unless `f` was trained to be iterable, `f∘f` computes nothing new —
it either approximates identity (measured: **98.5% pass-through**) or pushes the representation out of distribution.

## Experiments

| Approach | Params | Result |
|---|---|---|
| LoRA (attention q/k/v/o) | 3.4 M | GSM8K +6.7 pp (n=15, within noise) |
| Residual-injection loop (re-run L12–27) | 532 K | NLL +7.6%, **accuracy 0** |
| Multi-head cross-pass mixers (L15/19/23/27) | 3.1 M | **Harmful** (NLL worse) |
| Third loop pass (α₃ gated) | 1 scalar | **Negative ΔV**, dropped |
| Cross-expert routing (masked exclusion) | 2 scalars | **−0.04%**, disproved |
| Gate / early-exit judge | 3.16 M | 72% capture vs 69% entropy baseline |

## Three independent confirmations

| Source | Result |
|---|---|
| This project, clean held-out NLL | +7.6% / +24.2% / +9.3% |
| This project, GSM8K paired (n=15) | 80.0% vs 80.0%, flips 1:1 |
| [akhila_datta et al., 475 problems](https://x.com/Akhila_988) | 368 vs 368 — **exact tie**, 2× time |

## Engineering traps (the useful part)

1. **Chunk-level train/val split is self-deception** — `chunks(files)[:80]` over 72 files returns all 72;
   the slice never truncates. Produced fake gains of **+41% / +46% / +93%**.
   **Split by file first, then chunk each side.**

2. **GSM8K answer extraction** — taking the *last* number underreports accuracy to **20%**,
   because the model keeps inventing new Q/A pairs after answering.
   Fix: extract after `answer is` and stop generation there → same questions jump to **100%**.

3. **DynamicCache double-append** — `kv_prev = kv` does **not** work (in-place object).
   `kv.crop()` fails on `LinearAttentionLayer` (accepts only a negative count, and
   `activate_past_recording()` does not survive across steps).
   **Working solution: manual per-layer snapshot/restore** of
   `keys`/`values` (attention layers) and `conv_states`/`recurrent_states` (linear layers).

4. **Read-only cache** — even with correct KV handling, Pass-2's state contaminates all
   subsequent tokens (recurrent state is irreversible). Keep the **clean Pass-1 cache**,
   use Pass-2 only for the current token's logits.
   This **completely eliminates** the `333333...` / `100000...000` degeneration.

5. Others: V100 `NV_UFLUSH_FB_FLUSH` is a **driver-branch conflict**, not hardware failure;
   torch 2.11 dropped `sm_70`; SDPA flash/mem-efficient unsupported on sm_70;
   gradient checkpointing incompatible with custom MoE experts;
   `F.linear(x, dequant(w))` materializes weights and leaks 0.4–0.6 GiB per layer.

## When the conclusion changes

| Direction | Verdict |
|---|---|
| Different injection / gates / routing | ❌ All are `f∘f` |
| Knowledge-type benchmarks | 🟡 up to +2.64 pp reported, 0 on AIME/LCB |
| **Train the base with the loop** | ✅ "Only when the model is trained to loop does looping work" |
| **Latent CoT (draft slots)** | ⬜ Untested — iterations produce *new* content, not recomputation |

## What still works

| Component | Effect |
|---|---|
| LoRA domain adaptation | +6.7 pp (n=15, noisy) — 3.4 M params, single pass, zero overhead |
| Read-only cache trick | Eliminates generation collapse |
| Mixed-precision quantization | 39.89 GiB trainable base |
| Judge / early-exit gate | 72% capture of positive ΔV |

## Reproduction

```bash
load_mixed.py       # mixed-precision base loader (PackedExperts, dequant on demand)
quantize_mixed.py   # offline NF4 experts + int8 PLE
train_general.py    # 3-domain bridge training (code / math / Chinese novels)
gsm8k_gen.py        # GSM8K generative eval with read-only cache
budget.py           # early-exit budget curve
route_mask.py       # masked conditional exclusion routing
```

## Credits

- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) — original Open-Channel Pure-Recurrence
- [akhila_datta's replication](https://x.com/Akhila_988) — 475-problem independent verification
- Bojie Li — the 98.5% pass-through mechanism finding

MIT License.


---

## Update 2026-12-06 — Pass-2 exclusive adapter & MBPP benchmark

### Pass-2 exclusive LoRA + KL anchoring: training works, task gain is zero

Loss: CE only on error positions (P1 wrong or confidence < 0.7), KL(P1||P2) on stable positions — mathematically blocks the "sharpen 0.8 to 0.99 to lower loss" shortcut.

Training hit the target: error-position CE dropped 43% (3.40 → 1.95), KL held at 0.06, zero damage on stable positions.

But on 200 paired GSM8K questions:

| | T=1 | T=2 |
|---|---|---|
| Accuracy | 88.0% (176/200) | 89.5% (179/200) |
| fixed / broke | — | 8 / 5 |
| McNemar | — | **p = 0.58 (not significant)** |

The effect regressed with sample size: 6:1 at 70 questions (p=0.13) → 8:5 at 200 (p=0.58).

### New benchmark: MBPP

GSM8K is saturated at 88% — only 12% headroom. Switched to MBPP (execution-based grading):

| Config | pass@1 |
|---|---|
| Pass-1 baseline | **60.0%** (18/30) |
| Pass-2 (GSM8K adapter) | 60.0% (18/30) |
| MoE re-route consult α=0.3 | 56.7% (17/30) |
| Soft-token embedding | output corrupted (architecture incompatible) |

### Two approaches eliminated

**MoE re-route**: only patch L12–27 MLP — mask the experts pass-1 used, recompute, gate-fuse. 56.7% vs 60%, no gain.

**Soft-token**: `e_soft = Σ p_k·E[w_k]` fed back as an extra thinking position. Blocked by architecture — Qwen4 has a 20.5B PLE n-gram table at layer 2 keyed by token id; decoupling embeddings from input_ids corrupts the representation.
