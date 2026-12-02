# alang-intent-0.6b-v2

> **A-Lang 专用意图识别小模型**：把「智能体评测」的自然语言指令识别为 7 类动作。
> 基座 Qwen3-0.6B + LoRA 微调，**独立 test 集准确率 98.7%**，本地毫秒级推理、零 API 成本。

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Base](https://img.shields.io/badge/base-Qwen3--0.6B-blue)](https://huggingface.co/Qwen/Qwen3-0.6B)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA--r16-orange)](https://github.com/huggingface/peft)

---

## 模型概览

| 项 | 内容 |
|---|---|
| 模型名 | `alang-intent-0.6b-v2` |
| 基座模型 | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)（Apache-2.0） |
| 参数量 | 0.60B 基座 + LoRA r=16, alpha=32（可训练约 10.1M，1.66%） |
| 任务 | 7 类动作识别：`compare` / `press` / `chunk` / `kb_eval` / `eval` / `diagnose` / `list` |
| 方法 | LoRA（target: q/k/v/o + gate/up/down proj），bf16 |
| 训练设备 | Intel Arc 130T GPU（XPU），峰值显存 5756 MB，30.6 分钟 |
| 数据集 | train 1245 / dev 149 / test 159（holdout，模板级隔离） |
| 许可 | 微调产物与脚本 MIT；基座模型遵循 Qwen 的 Apache-2.0 |

本仓库只包含 **LoRA adapter 权重（40 MB）** 与 tokenizer 配置，不包含基座模型（1.5 GB）。
加载时从 HuggingFace 拉取官方基座 + 本仓库 adapter 即可。

---

## 评测结果（独立 test 集，非 dev）

| 指标 | 值 |
|---|---|
| **test accuracy** | **98.7%** |
| dev accuracy | 97.3% |
| 7 类随机基线 | 14.3% |
| 多数类基线 | 18.2%（compare） |

各类召回：

| compare | press | chunk | kb_eval | eval | diagnose | list |
|---:|---:|---:|---:|---:|---:|---:|
| 100.0% | 91.3% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

混淆矩阵仅 1 处错分：`press → eval`（2 次）。结论：模型确实学会了 7 类评测指令的意图，
远超随机与多数类基线。

---

## 快速加载

```bash
pip install transformers peft torch
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3-0.6B"
ADAPTER = "tian77-jq/alang-intent-0.6b-v2"   # 本仓库

tok = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype="bfloat16")
model = PeftModel.from_pretrained(model, ADAPTER)

# 7 类动作
ACTIONS = ["compare", "press", "chunk", "kb_eval", "eval", "diagnose", "list"]
prompt = "把下面指令分类到 compare/press/chunk/kb_eval/eval/diagnose/list 之一：\n帮我比较 langgraph 和 llamaindex\n答案："
inputs = tok(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=8)
print(tok.decode(out[0], skip_special_tokens=True))
# → compare
```

### 在 A-Lang 中使用

```python
from alang import parse_intent
it = parse_intent(
    "帮我比较 langgraph 和 llamaindex",
    local_model="Qwen/Qwen3-0.6B",
    local_adapter="tian77-jq/alang-intent-0.6b-v2",
)
print(it.action)   # compare
```

A-Lang 的 `parse_intent` 采用三级后端：云端 DeepSeek-V4-Pro（默认，带熔断）→ 本地微调模型 →
启发式规则。设 `ALANG_LOCAL_ONLY=1` 可强制只用本地模型，零联网。

---

## 训练细节

- **LoRA 配置**：r=16、alpha=32、dropout=0.05，target modules 为
  `q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj`。
- **训练超参**：3 epochs（最优 epoch=1）、lr=2e-4、batch=4 × grad_accum=16、
  max_len=256、seed=20261201、bf16。
- **数据隔离**：train/test 的 (scenario, template) 不相交，test 全部 holdout；
  先写基线门槛再评估，避免数据泄露。
- **数据来源**：A-Lang 评测指令模板合成（生成器见 A-Lang 仓库 `scripts/build_intent_dataset.py`）。
  CLINC150 / MASSIVE / BANKING77 / SNIPS 等开源语料仅用于设计标签体系，**未直接参与训练**。

完整的训练/评测脚本与数据集在 A-Lang 仓库：
- `scripts/build_intent_dataset.py` — 数据生成器
- `scripts/emit_intent_modelcard.py` — model card 生成器
- `scripts/finalize_intent.sh` — 训练完成后的评测流水线
- `data/intent/alang_intent_{train,dev,test}__v1.jsonl` — 数据集

---

## 文件清单

| 文件 | 说明 |
|---|---|
| `adapter_model.safetensors` | LoRA 权重（40 MB） |
| `adapter_config.json` | LoRA 配置（基座已改为 `Qwen/Qwen3-0.6B`） |
| `tokenizer.json` / `tokenizer_config.json` | Qwen2Tokenizer 配置 |
| `chat_template.jinja` | Qwen3 chat 模板 |
| `train_meta.json` | 训练元数据（超参、设备、指标） |

---

## 许可证

- 微调产物（adapter 权重、配置、脚本、数据）：**MIT**（见 [LICENSE](LICENSE)）
- 基座模型 Qwen3-0.6B：**Apache-2.0**，版权归阿里云通义千问团队所有

---

_由 A-Lang 项目开源 · 作者 tian77-jq · 2026-12_
