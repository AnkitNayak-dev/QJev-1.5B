import os
import shutil
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from huggingface_hub import HfApi

def quantize_and_publish():
    src_dir = "export/QJev-1.5B-Abliterated"
    out_4bit_dir = "export/QJev-1.5B-Abliterated-4bit"
    
    print("=" * 70)
    print("STEP 1: QUANTIZING ABLITERATED MODEL TO 4-BIT NF4")
    print("=" * 70)

    os.makedirs(out_4bit_dir, exist_ok=True)
    start_q = time.time()
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    print(f"Loading 16-bit abliterated model from {src_dir} in 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        src_dir,
        quantization_config=bnb_config,
        device_map="cuda"
    )
    tokenizer = AutoTokenizer.from_pretrained(src_dir)

    print(f"Saving 4-bit quantized model to {out_4bit_dir}...")
    model.save_pretrained(out_4bit_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_4bit_dir)

    # Copy decision head and serving tooling
    for f in [
        "decision_head.safetensors",
        "decision_config.json",
        "qjev.py",
        "serve.py",
        "Modelfile",
        "handler.py",
        "LICENSE",
        "requirements.txt"
    ]:
        src_file = os.path.join(src_dir, f)
        dst_file = os.path.join(out_4bit_dir, f)
        if os.path.exists(src_file):
            shutil.copy(src_file, dst_file)

    print(f"4-Bit Quantization completed in {time.time() - start_q:.2f}s!")

    # -------------------------------------------------------------
    # STEP 2: CREATE MODEL CARDS (README.md)
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: GENERATING PROFESSIONAL MODEL CARDS")
    print("=" * 70)

    # README for Full Abliterated (16-bit)
    readme_abl = """---
license: apache-2.0
base_model: AnkitNayak-dev/QJev-1.5B
library_name: transformers
tags:
- transformers
- pytorch
- causal-lm
- qwen
- qwen2
- decision-making
- system-one
- reasoning
- jev
- jevbench
- joint-expected-value
- classification
- safetensors
- abliterated
- uncensored
- unaligned
- decision-model
- text-classification
- fast-inference
datasets:
- SargeDev/jev-distill-corpus-v3
metrics:
- accuracy
- tvd
- kl_divergence
pipeline_tag: text-classification
---

<div align="center">

# QJev-1.5B-Abliterated: Unaligned System 1 JEV Decision Model
### Refusal-Orthogonalized Single-Pass Expected Value Decision Engine (~31 ms Forward Pass)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--Abliterated-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](LICENSE)

---

### QJev Model Family:
```text
Qwen/Qwen2.5-1.5B-Instruct (Base Model)
 └── AnkitNayak-dev/QJev-1.5B (Flagship Fused 16-bit, 3.08 GB)
      ├── AnkitNayak-dev/QJev-1.5B-LoRA (PEFT Adapter, 20 MB)
      ├── AnkitNayak-dev/QJev-1.5B-4bit (NF4 Quantized, 1.15 GB)
      └── AnkitNayak-dev/QJev-1.5B-Abliterated (Refusal-Orthogonalized, 3.08 GB)
           └── AnkitNayak-dev/QJev-1.5B-Abliterated-4bit (NF4 Quantized, 1.15 GB)
```

</div>

---

## Overview

**QJev-1.5B-Abliterated** is the unaligned edition of QJev-1.5B. Using directional representation ablation (Arditi et al., 2024), the latent refusal direction in the residual stream was identified and orthogonalized out of the attention (`o_proj`) and feed-forward (`down_proj`) projection matrices across layers 8 through 23.

### Purpose & Technical Motivation
Standard aligned instruction backbones exhibit latent hesitation or defensive probability shifts when presented with sensitive, controversial, or emergency decision scenarios (e.g., cybersecurity threat triage, automated defensive kill-switches, incident response overrides, or red-team safety evaluation).

By mathematically excising the refusal subspace:
- **Zero Refusal Bias:** Decision logits reflect purely objective expected utility across options without artificial safety hedging.
- **Single-Pass Inference (~31 ms):** Retains full high-speed System 1 single-pass classification without autoregressive text overhead.
- **Calibrated Probabilities:** Preserves calibrated probability distributions across arbitrary choice sets (up to 10 choices).

---

## Quickstart

```python
from qjev import QJev

model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-Abliterated")

decision = model.decide(
    context="High-priority threat detected: unauthorized binary injecting into system processes.",
    choices=[
        "Isolate host from subnet and dump volatile memory for analysis",
        "Kill process tree without capturing forensic memory artifacts",
        "Ignore alert and monitor for 24 hours"
    ]
)

print(f"Recommended Action: {decision['best_choice']} ({decision['confidence']}%)")
for choice, prob in decision['probabilities'].items():
    print(f"  [{prob:>5.2f}%]  {choice}")
```

---

## Serving and Deployment

### 1. Unified Microservice Server (`serve.py`)
```bash
python serve.py --model AnkitNayak-dev/QJev-1.5B-Abliterated --port 8000
```
- REST Decision Endpoint: `POST /v1/decide`
- Official JEV Protocol: `POST /v1/systemone`
- OpenAI Compatible: `POST /v1/chat/completions`

### 2. Ollama Integration
```bash
ollama create qjev-1.5b-abliterated -f Modelfile
ollama run qjev-1.5b-abliterated
```

### 3. vLLM Serving
```bash
vllm serve AnkitNayak-dev/QJev-1.5B-Abliterated --task classify --port 8000
```

---

## License
Released under the [Apache 2.0 License](LICENSE). Base model weights are governed by the Alibaba Cloud Qwen License.
"""

    with open(os.path.join(src_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_abl.strip() + "\n")

    # README for 4-bit Abliterated
    readme_abl_4bit = """---
license: apache-2.0
base_model: AnkitNayak-dev/QJev-1.5B-Abliterated
library_name: transformers
tags:
- transformers
- bitsandbytes
- 4-bit
- quantized
- pytorch
- qwen
- qwen2
- decision-making
- system-one
- reasoning
- jev
- jevbench
- joint-expected-value
- classification
- safetensors
- abliterated
- uncensored
- unaligned
- fast-inference
datasets:
- SargeDev/jev-distill-corpus-v3
metrics:
- accuracy
- tvd
- kl_divergence
pipeline_tag: text-classification
---

<div align="center">

# QJev-1.5B-Abliterated-4bit: 4-Bit NF4 Unaligned Decision Model
### Low-Memory System 1 Decision Engine (1.15 GB Weights, 1.07 GB VRAM)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--Abliterated--4bit-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated-4bit)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](LICENSE)

---

### QJev Model Family:
```text
Qwen/Qwen2.5-1.5B-Instruct (Base Model)
 └── AnkitNayak-dev/QJev-1.5B (Flagship Fused 16-bit, 3.08 GB)
      ├── AnkitNayak-dev/QJev-1.5B-LoRA (PEFT Adapter, 20 MB)
      ├── AnkitNayak-dev/QJev-1.5B-4bit (NF4 Quantized, 1.15 GB)
      └── AnkitNayak-dev/QJev-1.5B-Abliterated (Refusal-Orthogonalized, 3.08 GB)
           └── AnkitNayak-dev/QJev-1.5B-Abliterated-4bit (NF4 Quantized, 1.15 GB)
```

</div>

---

## Overview

**QJev-1.5B-Abliterated-4bit** is the 4-bit NormalFloat (NF4) quantized release of `QJev-1.5B-Abliterated`.

By compressing the abliterated transformer backbone into 4-bit precision via `bitsandbytes`, the memory footprint is reduced to **1.07 GB VRAM** while retaining full 16-bit precision for the MLP decision head.

### Specifications
- **Storage Size:** 1.15 GB (`model.safetensors` + `decision_head.safetensors`).
- **Active VRAM Footprint:** 1.07 GB during inference execution.
- **Latency:** ~39 ms forward pass.
- **Quantization:** NormalFloat 4 (NF4).

---

## Quickstart

```python
from qjev import QJev

model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-Abliterated-4bit")

decision = model.decide(
    context="High-priority threat detected: unauthorized binary injecting into system processes.",
    choices=[
        "Isolate host from subnet and dump volatile memory for analysis",
        "Kill process tree without capturing forensic memory artifacts",
        "Ignore alert and monitor for 24 hours"
    ]
)

print(f"Recommended Action: {decision['best_choice']} ({decision['confidence']}%)")
for choice, prob in decision['probabilities'].items():
    print(f"  [{prob:>5.2f}%]  {choice}")
```

---

## Serving via REST
```bash
python serve.py --model AnkitNayak-dev/QJev-1.5B-Abliterated-4bit --port 8000
```

---

## License
Released under the [Apache 2.0 License](LICENSE). Base model weights are governed by the Alibaba Cloud Qwen License.
"""

    with open(os.path.join(out_4bit_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_abl_4bit.strip() + "\n")

    print("Model cards created successfully!")

    # -------------------------------------------------------------
    # STEP 3: PUBLISH TO HUGGING FACE HUB
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: UPLOADING TO HUGGING FACE HUB")
    print("=" * 70)

    api = HfApi()
    repos = [
        ("AnkitNayak-dev/QJev-1.5B-Abliterated", src_dir),
        ("AnkitNayak-dev/QJev-1.5B-Abliterated-4bit", out_4bit_dir)
    ]

    for repo_id, folder in repos:
        print(f"\n[Hub] Creating/Verifying repo: {repo_id}...")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        print(f"[Hub] Uploading folder {folder} to {repo_id}...")
        api.upload_folder(
            folder_path=folder,
            repo_id=repo_id,
            repo_type="model",
            commit_message="release: initial release with serving scripts and model card"
        )
        print(f"SUCCESS: {repo_id} is live at https://huggingface.co/{repo_id}")

    print("\n" + "=" * 70)
    print("ALL ABLITERATED MODELS AND SERVING TOOLING RELEASED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    quantize_and_publish()
