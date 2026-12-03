# inkling-mol-hybrid

**Zero-training inference acceleration and mechanistic tools for looped MoE Transformers (`Inkling-2-Mini` / `TML-d24-varloop-research`).**

[中文说明](README.zh-CN.md) · [Interactive Companion Blog (GitHub Pages)](https://callmejie6.github.io/inkling-mol-hybrid/)

---

## Overview

Looped Transformers such as Thinking Machines Lab's **`Inkling-2-Mini`** (`thinkingmachines/TML-d24-varloop-research`, 26.4B MoE with 6 pre-loop + 12 looped + 6 post-loop layers) default to running the same loop depth $K$ for **both** prompt prefill and every single autoregressive decode token. At $K=3$, every generated token traverses `48` effective layers (`6 + 12×3 + 6`) and maintains `48` cache slots.

Inspired by **Mixture-of-Loops Transformer (MoLT)** ([Zhu et al., 2026](https://arxiv.org/abs/2611.34923v1)), **`inkling-mol-hybrid`** brings decoupled **Deep Prefill + Shallow Decode** directly to the pretrained `Inkling-2-Mini` checkpoint **with zero retraining and zero weight modification**:

1. **Deep Prefill (`K = 3`)**: Run the full 3-pass loop over the prompt (`48` layers), preserving bit-exact first-token logits (`max_abs_logit_diff = 0.0`).
2. **Deep-State Cache Transplant (`48L → 24L`)**: Before decoding token 2, transplant the deepest pass's KV cache **and all 4 short-convolution states (`conv_states`)** from `cache.layers[36:48]` into `cache.layers[6:18]`, and drop `cache.layers[24:]`.
3. **Shallow Decode (`K = 1`)**: Decode subsequent tokens in a single loop pass (`24` layers, half the persistent cache slots) while attending over deep Pass-3 prefix memories. Optionally enable **Adaptive Confidence Fallback** (`adaptive_mol_hybrid_generate`) to revert low-confidence tokens back to 3 passes.

```text
Standard Fixed-3:   Prefill [48L, 3 passes] ──► Cache [48 slots] ──► Decode [48L / token]
MoL-Hybrid-3:       Prefill [48L, 3 passes] ──► Transplant [36:48 → 6:18] & Trim [24 slots] ──► Decode [24L / token]
```

---

## Installation

```bash
git clone https://github.com/callmejie6/inkling-mol-hybrid.git
cd inkling-mol-hybrid
pip install -e .
```

Optional benchmark dependencies (`datasets`):

```bash
pip install -e ".[bench]"
```

---

## Quick Start

### 1. Drop-in `MoL-Hybrid-3` Generation

```python
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
from inkling_mol_hybrid import mol_hybrid_generate

model_id = "thinkingmachines/TML-d24-varloop-research"
tok = AutoTokenizer.from_pretrained(model_id)
model = Inkling2LoopForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

inputs = tok(["Explain why Anderson acceleration helps damped fixed-point loops:"], return_tensors="pt").to(model.device)
out = mol_hybrid_generate(
    model,
    inputs["input_ids"],
    inputs["attention_mask"],
    prefill_passes=3,
    decode_passes=1,
    max_new_tokens=128,
)
print(tok.decode(out.sequences[0], skip_special_tokens=True))
print(f"Cache slots: {out.cache_layers_before} -> {out.cache_layers_after} | Decode: {out.decode_time_s:.2f}s")
```

### 2. Adaptive Confidence Fallback (Single-Sequence)

```python
from inkling_mol_hybrid import adaptive_mol_hybrid_generate

out = adaptive_mol_hybrid_generate(
    model,
    inputs["input_ids"],
    inputs["attention_mask"],
    prefill_passes=3,
    fast_decode_passes=1,
    fallback_passes=3,
    confidence_threshold=0.5,
    max_new_tokens=128,
)
print(f"Fallback rate: {out.fallback_rate:.1%}")
```

### 3. Targeted `L9–L11` Message-Gate Control (Extractive QA Only)

```python
from inkling_mol_hybrid import message_gate_surgery

# Keeps the protective forget gate (1 - f) * h while silencing the additive message g * m in L9-L11.
# Recommended ONLY for extractive QA / RAG span fidelity (see Honest Boundaries below).
with message_gate_surgery(model, layers=(9, 10, 11), mode="msg_scale", gamma=0.0):
    out = model.generate(**inputs, max_new_tokens=16)
```

---

## Experimental Results

All experiments below were run on **`thinkingmachines/TML-d24-varloop-research`** (NF4 routed experts + BF16 core, `transformers==5.25.0`) with zero weight training.

### 1. `MoL-Hybrid-3` Speedup & Quality

| Benchmark / Suite | `Fixed-3` Baseline | `MoL-Hybrid-3` | Speedup | Persistent Cache |
| :--- | :---: | :---: | :---: | :---: |
| **Long Multi-Token CoT & QA (`Exp N + N2`, 4 tasks)** | 100% ref (`613 ms/tok` decode) | **Matches 4/4 task hit rates** (`280 ms/tok` decode) | **`2.19×` decode** (`~1.89×` E2E) | `48L → 24L` (**50%**) |
| **`TriviaQA` (`rc.nocontext`, n=160, 10 tok)** | `F1 = 34.29%` (`242.2s`) | **`F1 = 35.26%`** (`146.8s`, `87.5%` clause agree) | **`1.65×` E2E** | `48L → 24L` (**50%**) |
| **`HotpotQA` (`distractor`, n=120, 10 tok)** | `EM = 65.8%`, `F1 = 79.32%` (`246.6s`) | `EM = 65.0%`, **`F1 = 79.44%`** (`174.7s`, 4/4 loop wins kept) | **`1.41×` E2E** | `48L → 24L` (**50%**) |

> Startup logit parity check on `MoL-Hybrid-3`: **`max_abs_logit_diff = 0.0`** on the first generated token.

### 2. Public Benchmark Regime Split: `L9–L11` Message-Gate Surgery & Native Loop Scaling

Testing on real public benchmarks exposes a sharp, task-dependent boundary rather than a universal free lunch:

| Public Benchmark | `p1_base` | `p2_base` | `p3_base` | `p4_base` | `p3_no_msg_L9_11` (`γ=0`) | `p3_bypass_L9_11` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMLU-Pro`** (n=200, 10-choice) | `46.0%` | `56.0%` | `60.0%` | **`62.0%`** | `59.0%` (`5W/7L`) | `57.0%` (`3W/9L`) |
| **`HotpotQA`** (n=120, EM / F1) | `68.3% / 79.37%` | — | `65.8% / 79.32%` | — | **`69.2% / 82.60%` (`4W/0L`)** | `67.5% / 81.63%` (`5W/3L`) |
| **`GSM8K`** (n=64, 2-shot CoT) | `81.25%` (`52/64`) | — | **`89.06%`** (`57/64`) | — | — | — |

- **Where `L9–L11` message removal helps (`HotpotQA`)**: Preserves **4/4 (100%)** of native `p3`'s multi-hop reasoning gains over `p1` while preventing parametric span over-rewriting (e.g. `Thames → River Thames`, `Ernst & Young → EY`, `March and April → March`), yielding **`4W / 0L`** EM and **`+3.28%` F1**.
- **Where `L9–L11` message removal hurts (`MMLU-Pro`)**: Hard 10-choice reasoning relies strongly on loop depth (`46% → 62%` across `p1 → p4`), and weakening `L9–L11` degrades accuracy monotonically (`p4: 62.0% → 58.5% → 56.5%`). **Do not disable `L9–L11` globally.**
- **On-manifold Anderson (`aa1_extrapolate`)**: At 4 passes on `MMLU-Pro`, zero-extra-forward `p4_aa234_b0.8` achieves **`61.5%`** with the **best full-vocabulary gold log-prob (`-1.4189`)** across all 10 arms. At 5 passes (`Exp T1b`), `AA345` reduces the independent native fixed-point residual $\|F_{\text{native}}(x)-x\|/\|x\|$ to **`0.04768`**, beating native `Pass 8` (`0.05271`) with zero extra forward passes.

---

## Reproducing Benchmarks & Tests

Run the CPU unit test suite (no GPU or checkpoint download required):

```bash
python -m unittest discover -s tests -v
```

Run the standalone public benchmark suite on a GPU with `Inkling-2-Mini`:

```bash
python benchmarks/run_public_bench.py \
  --model thinkingmachines/TML-d24-varloop-research \
  --benchmarks mmlu_pro triviaqa hotpotqa gsm8k \
  --output results.json
```

---

## Honest Limitations

- **`MoL-Hybrid-3` decode boundary**: Works best when the core reasoning is resolved during deep prefill or flows smoothly through CoT. For tasks where rare mid-generation tokens require sudden deep re-computation, use `adaptive_mol_hybrid_generate`.
- **No weights redistributed**: This repository contains inference code, benchmarks, and analysis only; model weights remain hosted by Thinking Machines Lab.
- **`GSM8K` note**: The `p1` (`81.25%`) vs `p3` (`89.06%`) baselines were recorded on an L4 GPU before runtime recycling; running `benchmarks/run_public_bench.py --benchmarks gsm8k` on an A100 completes all `MoL-Hybrid-3` + `maj@3` arms cleanly.

---

## Acknowledgments & References

- **MoLT**: Zhu et al. (2026), *Mixture-of-Loops Transformer*, [arXiv:2611.34923v1](https://arxiv.org/abs/2611.34923v1).
- **Base Model**: Thinking Machines Lab, [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (`Inkling-2-Mini`).
- **Anderson Acceleration**: Walker & Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*, SIAM J. Numer. Anal. 49(4).

---

## License

MIT License © 2026 [callmejie6](https://github.com/callmejie6). See [LICENSE](LICENSE).
