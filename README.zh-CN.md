# inkling-mol-hybrid

**面向循环 MoE Transformer（`Inkling-2-Mini` / `TML-d24-varloop-research`）的零训练推理加速库与机制工具箱。**

[English README](README.md) · [在线交互式研究博客（GitHub Pages）](https://callmejie6.github.io/inkling-mol-hybrid/)

---

## 项目简介

Thinking Machines Lab 发布的 **`Inkling-2-Mini`**（`thinkingmachines/TML-d24-varloop-research`，26.4B MoE，结构为 6 层前置 + 12 层循环 + 6 层后置）在默认推理中对 **Prefill（读题）** 与 **每一个 Decode token（逐字输出）** 使用相同的循环轮数 $K$。在 $K=3$ 下，每生成 1 个新 token 都要走 `48` 层有效计算并维护 `48` 层缓存槽位。

受 **Mixture-of-Loops Transformer (MoLT)**（[Zhu et al., 2026](https://arxiv.org/abs/2611.34923v1)）启发，**`inkling-mol-hybrid`** 将“**深 Prefill + 浅 Decode**”以**零训练、零权重改动**的方式直接移植到预训练 `Inkling-2-Mini` 上：

1. **深层 Prefill（`K = 3`）**：完整跑满 3 轮（`48` 层），透彻完成题干理解与深层检索，首 token 输出与原生 `Fixed-3` **比特级一致**（`max_abs_logit_diff = 0.0`）。
2. **深层缓存“换芯”（`48L → 24L`）**：进入 Decode 前，将第 3 轮最深循环的 KV Cache **连同全部 4 路短卷积状态（`conv_states`）** 从 `cache.layers[36:48]` 移植到 `cache.layers[6:18]`，并裁掉 `cache.layers[24:]`。
3. **极速浅层 Decode（`K = 1`）**：后续 token 仅过 1 轮循环（`24` 层，持久缓存槽位减半），同时注意力层直接读取 Pass-3 留下的深层前缀记忆；可选开启 **Adaptive 置信度回退**（`adaptive_mol_hybrid_generate`），仅在低置信度卡点 token 临时切回 3 轮。

---

## 安装

```bash
git clone https://github.com/callmejie6/inkling-mol-hybrid.git
cd inkling-mol-hybrid
pip install -e .
```

如需运行公开大榜评测脚本（安装 `datasets`）：

```bash
pip install -e ".[bench]"
```

---

## 快速上手

```python
import torch
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
from inkling_mol_hybrid import mol_hybrid_generate

model_id = "thinkingmachines/TML-d24-varloop-research"
tok = AutoTokenizer.from_pretrained(model_id)
model = Inkling2LoopForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

inputs = tok(["解释为什么循环 Transformer 在后期会出现奇偶阻尼振荡："], return_tensors="pt").to(model.device)
out = mol_hybrid_generate(
    model,
    inputs["input_ids"],
    inputs["attention_mask"],
    prefill_passes=3,
    decode_passes=1,
    max_new_tokens=128,
)
print(tok.decode(out.sequences[0], skip_special_tokens=True))
```

如需在抽取式问答 / RAG 场景下防止 `L9–L11` 过度改写片段（**注意：切勿在硬多选推理任务上全局开启**）：

```python
from inkling_mol_hybrid import message_gate_surgery

with message_gate_surgery(model, layers=(9, 10, 11), mode="msg_scale", gamma=0.0):
    out = model.generate(**inputs, max_new_tokens=16)
```

---

## 实测数据与诚实边界

以下结果均基于 **`thinkingmachines/TML-d24-varloop-research`**（NF4 专家 + BF16 主干，`transformers==5.25.0`），**零训练**：

### 1. `MoL-Hybrid-3` 加速与质量对比

| 基准任务 | `Fixed-3`（原生 3 轮） | `MoL-Hybrid-3`（3 轮读题 + 1 轮解码） | 实测提速 | 持久缓存槽位 |
| :--- | :---: | :---: | :---: | :---: |
| **长输出 CoT & 多任务（`Exp N + N2`，4 任务）** | 基准（`613 ms/tok` 解码） | **4/4 任务命中率 100% 追平**（`280 ms/tok`） | **`2.19×` 解码**（端到端 `~1.89×`） | `48L → 24L`（减半） |
| **`TriviaQA`（`rc.nocontext`, n=160, 10 tok）** | `F1 = 34.29%`（`242.2s`） | **`F1 = 35.26%`**（`146.8s`，首子句一致率 `87.5%`） | **`1.65×` 端到端** | `48L → 24L`（减半） |
| **`HotpotQA`（`distractor`, n=120, 10 tok）** | `EM = 65.8%`, `F1 = 79.32%`（`246.6s`） | `EM = 65.0%`, **`F1 = 79.44%`**（`174.7s`，保住 4/4 多跳增益） | **`1.41×` 端到端** | `48L → 24L`（减半） |

### 2. 公开大榜揭示的任务分水岭（`L9–L11` 消息门手术与循环深度）

| 公开基准 | `p1_base` | `p2_base` | `p3_base` | `p4_base` | `p3_no_msg_L9_11` (`γ=0`) | `p3_bypass_L9_11` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMLU-Pro`**（n=200，10 选 1） | `46.0%` | `56.0%` | `60.0%` | **`62.0%`** | `59.0%`（`5W/7L`） | `57.0%`（`3W/9L`） |
| **`HotpotQA`**（n=120，EM / F1） | `68.3% / 79.37%` | — | `65.8% / 79.32%` | — | **`69.2% / 82.60%`（`4W/0L`）** | `67.5% / 81.63%`（`5W/3L`） |
| **`GSM8K`**（n=64，2-shot CoT） | `81.25%`（`52/64`） | — | **`89.06%`**（`57/64`） | — | — | — |

- **`HotpotQA` 收益来源**：保留保护性遗忘门 `(1-f)h`、仅去掉 `L9–L11` 加性消息 `g·m`，完整保住了 `p3` 相对 `p1` 的全部 4 道多跳硬推理增益，同时止住了对原文片段的过度改写（如 `Thames → River Thames`、`Ernst & Young → EY`），实现 **`4 胜 0 负`** 与 **`F1 +3.28%`**。
- **`MMLU-Pro` 警示**：在原生循环本身持续大幅涨分（`46% → 62%`）的硬推理任务上，`L9–L11` 消息在承担核心计算，削弱它们会单调掉分（`p4: 62.0% → 56.5%`），因此**绝不能全任务全局关闭**。
- **纯流形 Anderson 加速**：4 轮零额外前向的 `p4_aa234_b0.8` 在 `MMLU-Pro` 上拿到 `61.5%` 及全表最佳全词表对数概率（`-1.4189`）；5 轮 `AA345` 在独立原生算子检验下将全态不动点残差压到 **`0.04768`**，直接优于多跑 3 轮的原生 `Pass 8`（`0.05271`）。

---

## 本地单元测试与复现

无需 GPU 即可秒跑全部单元测试：

```bash
python -m unittest discover -s tests -v
```

---

## 致谢与协议

- 思路源自 **MoLT**（Zhu et al., 2026, [arXiv:2611.34923v1](https://arxiv.org/abs/2611.34923v1)），基础模型致谢 **Thinking Machines Lab**（[`TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)）。本仓库不重新分发任何模型权重。
- 采用 [MIT License](LICENSE) 开源 © 2026 [callmejie6](https://github.com/callmejie6)。
