#!/usr/bin/env python3
"""纯标准库校验下载的模型文件完整性（不需要 torch / transformers）。

用法：python verify_download.py
检查：adapter 权重 safetensors 头合法、配置 JSON 可解析、base_model 路径正确、必需文件齐全。
"""
import json
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED = [
    "adapter_model.safetensors", "adapter_config.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "train_meta.json", "README.md", "LICENSE",
]

ok = True
for f in REQUIRED:
    p = HERE / f
    if not p.exists():
        print("[FAIL] 缺少文件:", f); ok = False
    else:
        print("[OK] %-28s %d bytes" % (f, p.stat().st_size))

# 校验 safetensors 头
st = HERE / "adapter_model.safetensors"
if st.exists():
    with st.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    n_tensors = len([k for k in header if k != "__metadata__"])
    print("[OK] safetensors 头合法，张量数=%d" % n_tensors)
    if n_tensors < 10:
        print("[WARN] 张量数偏少，可能下载不完整"); ok = False

# 校验配置
cfg = json.loads((HERE / "adapter_config.json").read_text(encoding="utf-8"))
base = cfg.get("base_model_name_or_path")
print("[OK] base_model =", base)
if base != "Qwen/Qwen3-0.6B":
    print("[WARN] base_model 非官方 ID"); ok = False
print("[OK] LoRA r=%s alpha=%s" % (cfg.get("r"), cfg.get("lora_alpha")))

print("\n结果:", "全部通过 ✅" if ok else "存在问题 ❌")
raise SystemExit(0 if ok else 1)
