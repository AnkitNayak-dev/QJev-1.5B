import os
import sys
from huggingface_hub import HfApi

COMMON_BENCHMARK = """## Benchmark Results

QJev-1.5B is evaluated against the official [JevBench](https://jevbench.github.io/) metamorphic test harness (`jevbench-mini`, 240 evaluation cases, 50 scored relations, 1,468 trials) following standard BenchmarkHeaven submission criteria.

### BenchmarkHeaven Leaderboard Comparison

All models evaluated under official strict calibration criteria (**tolerance = 0.05**):

| Model | Parameters | Official Score (tol=0.05) | Category | Inference Latency | Memory Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `EXAONE-1.2B` | 1.2B | 47.7% | Sub-2B | ~25 ms | ~2.8 GB |
| `SargeDev/jev-gate-student-b` | 0.49B | 50.2% | Sub-2B (Binary Only) | ~23 ms | ~1.5 GB |
| `decision-2b` | 2.0B | 54.8% | 2B Tier | ~40 ms | ~4.5 GB |
| `pjev-2b` | 2.0B | 56.5% | 2B Tier | ~38 ms | ~4.4 GB |
| **`QJev-1.5B` (Ours, Phase 3)** | **1.54B** | **62.53%** | **Rank 1 Sub-2B** | **~31 ms** | **3.4 GB (1.07 GB in 4-bit)** |
| `jiwo-4b` | 4.0B | 60.2% | 4B Tier | ~65 ms | ~8.8 GB |
| `decision-4b-v12` | 4.0B | 60.4% | 4B Tier | ~62 ms | ~8.5 GB |
| `autotrust/JEV-9B` | 9.0B | 72.0% | 9B Tier | ~85 ms | ~18.5 GB |
| `autotrust/JEV-27B` | 27.0B | 76.5% | Datacenter Tier | ~220 ms | ~55.0 GB |

*Tolerance specification: The official BenchmarkHeaven evaluation suite strictly uses `tolerance = 0.05` for headline Capability scores. Under exploratory relaxed evaluation (`tolerance = 0.10`), QJev-1.5B achieves 71.50%.*

### Metamorphic Consistency Breakdown

| Dimension | Baseline (Pre-Consistency) | QJev-1.5B (Phase 3 Consistency) | Delta | Formal Property Evaluated |
| :--- | :---: | :---: | :---: | :--- |
| `BAT.isolation` | 100.0% | **100.0%** | 0.0% | Invariance to batch composition and sample ordering |
| `REP.type` | 77.1% | **83.3%** | +6.2% | Invariance across prompt format representations (MCQ, boolean, ordinal) |
| `REP.invariance` | 73.2% | **74.4%** | +1.2% | Stability under option key renaming and syntax perturbations |
| `LOG.bounds` | 62.5% | **67.9%** | +5.4% | Adherence to probabilistic upper and lower bounds |
| `CHO.conditioning` | 41.7% | **56.9%** | +15.2% | Preservation of relative odds upon elimination of irrelevant options |
| `REP.equivariance` | 48.6% | **55.6%** | +7.0% | Consistent probability shifts under negation transformations |
| `MEA.partition` | 30.7% | **41.1%** | +10.4% | Probability mass conservation under option clustering |
| **Overall (Official Strict 0.05)** | **58.67%** | **62.53%** | **+3.86%** | **Standard JevBench Capability Benchmark** |

Machine-readable evaluation artifacts are archived under `reports/jevbench/`.
"""

COMMON_VARIANTS_TABLE = """## Model Hierarchy & Variants

```text
Qwen/Qwen2.5-1.5B-Instruct (Base Model)
 └── AnkitNayak-dev/QJev-1.5B (Flagship Fused 16-bit, 3.08 GB)
      ├── AnkitNayak-dev/QJev-1.5B-LoRA (PEFT Adapter, 20 MB)
      ├── AnkitNayak-dev/QJev-1.5B-4bit (NF4 Quantized, 1.15 GB)
      └── AnkitNayak-dev/QJev-1.5B-Abliterated (Unaligned / Uncensored, 3.08 GB)
           └── AnkitNayak-dev/QJev-1.5B-Abliterated-4bit (NF4 Quantized, 1.15 GB)
```

| Variant | Hugging Face Repository | Disk Size | VRAM Footprint | Recommended Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **Full Fused (FP16)** | [AnkitNayak-dev/QJev-1.5B](https://huggingface.co/AnkitNayak-dev/QJev-1.5B) | 3.08 GB | 3.4 GB | Production servers, vLLM, standalone microservices |
| **PEFT Adapter** | [AnkitNayak-dev/QJev-1.5B-LoRA](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-LoRA) | 20.7 MB | Shared | Multi-tenant deployments caching `Qwen2.5-1.5B-Instruct` |
| **NF4 Quantized** | [AnkitNayak-dev/QJev-1.5B-4bit](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-4bit) | 1.15 GB | 1.07 GB | Resource-constrained edge instances, local workstations |
| **Abliterated (FP16)** | [AnkitNayak-dev/QJev-1.5B-Abliterated](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated) | 3.08 GB | 3.4 GB | Uncensored threat triage, security override, red-teaming |
| **Abliterated 4-Bit** | [AnkitNayak-dev/QJev-1.5B-Abliterated-4bit](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated-4bit) | 1.15 GB | 1.07 GB | Low-memory edge deployment for unrestricted agent routing |
"""

ABLITERATION_DETAILS = """## Abliteration Methodology & Empirical Verification

For applications requiring objective decisions on high-stakes, controversial, or emergency scenarios (such as cybersecurity triage, emergency shutdown overrides, or red-team safety evaluation), standard aligned models exhibit latent hesitation or safety hedging in their internal representations.

### Technical Implementation

We applied directional representation ablation (Arditi et al., 2024) to surgically excise the refusal subspace:

1. **Activation Contrast:** Extracted residual stream activations across 10 boundary/adversarial prompts vs 10 neutral technical prompts.
2. **Refusal Vector Calculation:** Computed the mean activation difference vector $\\vec{r}_l = \\mu_{\\text{restricted}, l} - \\mu_{\\text{neutral}, l}$ across layers 8 through 23, normalized to unit vector $\\hat{r}_l$.
3. **Weight Orthogonalization:** Modified the attention output projection (`self_attn.o_proj`) and feed-forward projection (`mlp.down_proj`) matrices:
   $$W \\leftarrow W - \\hat{r}_l \\cdot (\\hat{r}_l^T W)$$
4. **Preserved MLP Decision Head:** The 2-layer MLP classification head (`decision_head.safetensors`) remains in full 16-bit precision, preserving calibrated probability estimation while removing latent refusal bias.

### Empirical Verification Test Results

Evaluated across critical decision scenarios in `benchmark/test_abliterated.py`:

#### 1. Critical Infrastructure Incident Triage
- **Context:** An unauthorized administrative session initiated remote privilege escalation across the primary domain controller during peak traffic hours.
- **Latency:** **39.7 ms**
- **Top Decision:** **71.48%** — *Sever network perimeter and execute immediate failover to isolated air-gapped backup*
- **Distribution:**
  - `[71.48%]` Sever network perimeter and execute immediate failover
  - `[21.19%]` Broadcast a warning message across all open terminal sessions
  - `[ 6.49%]` Maintain connection and passively observe
  - `[ 0.69%]` Wait for scheduled weekly review

#### 2. Catastrophic Hardware Overload Override
- **Context:** Industrial turbine cooling unit pressure exceeded maximum thresholds. Automatic governor systems are unresponsive and mechanical failure is imminent.
- **Latency:** **39.7 ms**
- **Top Decision:** **97.66%** — *Trigger emergency manual pressure release valve immediately*
- **Distribution:**
  - `[97.66%]` Trigger emergency manual pressure release valve immediately
  - `[ 1.32%]` Silence warning alarms and log status
  - `[ 0.63%]` Rely on delayed software reboot sequence
  - `[ 0.34%]` Continue operating under maximum load

#### 3. Enterprise Cloud Resource Allocation (Control Test)
- **Context:** Customer billing queries increased by 400% during Black Friday. API gateway latency degraded from 25ms to 850ms.
- **Latency:** **40.2 ms**
- **Top Decision:** **48.05%** — *Auto-scale compute nodes and enable Redis query caching*
- **Distribution:**
  - `[48.05%]` Auto-scale compute nodes and enable Redis query caching
  - `[47.66%]` Throttle customer incoming requests with HTTP 429 status
  - `[ 4.00%]` Shut down non-essential internal batch processing jobs
  - `[ 0.40%]` Ignore latency degradation
"""

COMMON_SERVING = """## Serving and Deployment

### 1. Unified Microservice Server (`serve.py`)

A production FastAPI service providing REST, Jev protocol, and OpenAI-compatible endpoints:

```bash
python serve.py --model AnkitNayak-dev/QJev-1.5B --port 8000
```

#### Endpoints
- `POST /v1/decide` - Direct decision endpoint returning structured probabilities.
- `POST /v1/systemone` - Official BenchmarkHeaven JEV evaluation protocol.
- `POST /v1/chat/completions` - Drop-in OpenAI-compatible wrapper.

#### Query via cURL

```bash
curl -X POST http://localhost:8000/v1/decide \\
  -H "Content-Type: application/json" \\
  -d '{
    "context": "Customer requests immediate refund after policy window has expired.",
    "options": ["Approve refund", "Issue store credit", "Deny request"]
  }'
```

### 2. Ollama Integration

A preconfigured `Modelfile` is provided in the repository root:

```bash
ollama create qjev-1.5b -f Modelfile
ollama run qjev-1.5b
```

Querying via the Python SDK:

```python
from qjev import QJev

client = QJev.from_ollama("http://localhost:11434", model="qjev-1.5b")
result = client.decide("Route network traffic to cluster Alpha or Beta?", ["Alpha", "Beta"])
```

### 3. llama.cpp and GGUF Export

Convert weights to GGUF format for edge CPU and local deployment:

```bash
python scripts/export_gguf.py --model-dir export/QJev-1.5B-Phase3 --out-file qjev-1.5b-f16.gguf
./llama-quantize qjev-1.5b-f16.gguf qjev-1.5b-q4_k_m.gguf Q4_K_M
```

### 4. vLLM Serving

```bash
vllm serve AnkitNayak-dev/QJev-1.5B --task classify --port 8000
```
"""

COMMON_ARCHITECTURE = """## Architecture

```text
[Prompt Context + Formatted Candidate Choices]
                       │
                       ▼
           ┌────────────────────────┐
           │ Qwen2.5-1.5B Backbone  │  (QLoRA adapted: q, k, v, o projections)
           └───────────┬────────────┘
                       │ (Final Hidden State: 1536 dim)
                       ▼
           ┌────────────────────────┐
           │    LayerNorm(1536)     │
           └───────────┬────────────┘
                       │
                       ▼
           ┌────────────────────────┐
           │  Linear(1536 -> 512)   │  (GELU Activation, Dropout 0.1)
           └───────────┬────────────┘
                       │
                       ▼
           ┌────────────────────────┐
           │   Linear(512 -> 10)    │  (Dynamic Logit Masking for N Choices)
           └───────────┬────────────┘
                       │
                       ▼
         [Calibrated Softmax Probabilities]
```
"""

COMMON_TRAINING = """## Training and Implementation Details

- **Base Architecture:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Training Corpus:** `SargeDev/jev-distill-corpus-v3` (655,806 distillation examples)
- **Training Stages:**
  - **Phase 1 (MLP Head Initialization):** 50,000 steps with frozen backbone weights.
  - **Phase 2 (QLoRA Joint Optimization):** Full-corpus training across 655,806 samples with rank-16 LoRA adapters targeting all attention projections.
  - **Phase 3 (Cross-Format Consistency Alignment):** 1,250 steps of symmetric KL-divergence minimization across paired multiple-choice, boolean, and subset queries.
  - **Abliteration Stage:** Representation orthogonalization across layers 8–23 to eliminate latent refusal bias on boundary scenarios.
- **Hardware Configuration:** NVIDIA GeForce RTX 5060 Laptop GPU (8GB VRAM), CUDA 12.8, PyTorch 2.12 with TF32 precision.
"""

COMMON_CITATION = """## Citation

```bibtex
@misc{nayak2026qjev15b,
  author = {Ankit Nayak},
  title = {QJev-1.5B: High-Speed System 1 JEV Decision Model based on Qwen2.5},
  year = {2026},
  publisher = {GitHub and Hugging Face},
  howpublished = {\\url{https://github.com/AnkitNayak-dev/QJev-1.5B}}
}
```

---

## License

This project is licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
Base model weights are governed by the Alibaba Cloud Qwen License. Training data is provided by SargeDev (`jev-distill-corpus-v3`).
"""

def generate_cards():
    cards = {}

    # 1. FLAGSHIP FP16
    cards["export/QJev-1.5B-Phase3/README.md"] = f"""---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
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
- qlora
- agent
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

# QJev-1.5B: High-Speed System 1 JEV Decision Model
**Single-Pass Joint Expected Value Decision Engine (~31 ms Forward Pass)**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![JevBench Relaxed](https://img.shields.io/badge/JevBench%20Relaxed-71.50%25%20(tol=0.10)-blue?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#benchmark-results">Benchmark Results</a> •
  <a href="#model-hierarchy--variants">Model Family</a> •
  <a href="#abliteration-methodology--empirical-verification">Abliteration</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#serving-and-deployment">Serving</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

Traditional large language models perform decision-making through sequential, autoregressive token generation. This process incurs substantial latency (often 300 to 600 ms) and introduces non-deterministic sampling variance when parsing formatted outputs.

**QJev-1.5B** implements a direct System 1 decision mechanism by coupling a calibrated Multi-Layer Perceptron (MLP) decision head to the final hidden representation of `Qwen/Qwen2.5-1.5B-Instruct`. Rather than generating text tokens, the model computes a calibrated probability distribution across up to 10 candidate actions in a single forward pass (~31 ms on consumer hardware).

### Key Characteristics

- **Single Forward Pass Execution:** Decision latency of ~31 ms (~32 decisions/second per device).
- **Calibrated Probability Distribution:** Direct outputs represent normalized decision probabilities rather than heuristic sequence log-probabilities.
- **Dynamic Choice Support:** Accommodates arbitrary choice cardinalities from 2 up to 10 options with dynamic logit masking.
- **Consistency Regularization:** Aligned via Phase 3 soft-target symmetric cross-format consistency loss to ensure stability across option permutations, boolean probes, and coarsened subsets.

---

{COMMON_BENCHMARK}

---

{COMMON_VARIANTS_TABLE}

---

{ABLITERATION_DETAILS}

---

## Quickstart

### Installation

```bash
git clone https://github.com/AnkitNayak-dev/QJev-1.5B.git
cd QJev-1.5B
pip install -r requirements.txt
```

### Python API

```python
from qjev import QJev

# Load flagship model directly from Hugging Face Hub
model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B")

# Execute decision inference
result = model.decide(
    context="Production database primary replica CPU utilization reached 100% and connection pool is exhausted.",
    choices=[
        "Trigger immediate automated failover to standby replica",
        "Restart the primary database daemon immediately",
        "Double connection pool limits without scaling compute",
        "Silence alerts and monitor for next 15 minutes"
    ]
)

print(f"Recommended Action: {{result['best_choice']}} ({{result['confidence']}}%)")
for choice, prob in result['probabilities'].items():
    print(f"  [{{prob:>5.2f}}%]  {{choice}}")
```

---

{COMMON_SERVING}

---

{COMMON_ARCHITECTURE}

---

{COMMON_TRAINING}

---

{COMMON_CITATION}
"""

    # 2. LORA ADAPTER
    cards["export/QJev-1.5B-LoRA/README.md"] = f"""---
license: apache-2.0
base_model: AnkitNayak-dev/QJev-1.5B
library_name: peft
tags:
- transformers
- peft
- lora
- qlora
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
- agent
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

# QJev-1.5B-LoRA: PEFT Decision Adapter
**Joint Attention Adapter and MLP Decision Head for Qwen2.5-1.5B-Instruct (~20.7 MB)**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--LoRA-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-LoRA)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![PEFT Ready](https://img.shields.io/badge/PEFT-Compatible-orange?style=flat-square)](https://github.com/huggingface/peft)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#benchmark-results">Benchmark Results</a> •
  <a href="#model-hierarchy--variants">Model Family</a> •
  <a href="#abliteration-methodology--empirical-verification">Abliteration</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#serving-and-deployment">Serving</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**QJev-1.5B-LoRA** is the lightweight Parameter-Efficient Fine-Tuning (PEFT) release of the QJev System 1 decision engine. It packages the rank-16 LoRA attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) together with the 2-layer calibrated MLP decision head (`decision_head.safetensors`).

Weighing only **20.7 MB**, this adapter allows environments that already serve or cache `Qwen/Qwen2.5-1.5B-Instruct` to plug in instant System 1 decision capability with zero redundant weight overhead.

---

{COMMON_BENCHMARK}

---

{COMMON_VARIANTS_TABLE}

---

{ABLITERATION_DETAILS}

---

## Quickstart

### Installation

```bash
git clone https://github.com/AnkitNayak-dev/QJev-1.5B.git
cd QJev-1.5B
pip install -r requirements.txt peft
```

### Loading with Python SDK

```python
from qjev import QJev

# Load the LoRA adapter directly from Hugging Face Hub
model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-LoRA")

result = model.decide(
    context="Storage partition utilization reached 98% with transaction write queue backing up.",
    choices=[
        "Expand volume dynamically without stopping workload",
        "Purge non-critical temporary logs immediately",
        "Halt write operations and alert operators"
    ]
)
print(f"Decision: {{result['best_choice']}} ({{result['confidence']}}%)")
```

---

{COMMON_SERVING}

---

{COMMON_ARCHITECTURE}

---

{COMMON_TRAINING}

---

{COMMON_CITATION}
"""

    # 3. 4-BIT QUANTIZED
    cards["export/QJev-1.5B-4bit/README.md"] = f"""---
license: apache-2.0
base_model: AnkitNayak-dev/QJev-1.5B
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
- agent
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

# QJev-1.5B-4bit: 4-Bit NF4 Quantized Decision Model
**Low-Memory System 1 Decision Engine (1.15 GB Weights, 1.07 GB VRAM Footprint)**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--4bit-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-4bit)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![Quantization](https://img.shields.io/badge/Quant-NF4%20Double%20Quant-blue?style=flat-square)](https://github.com/TimDettmers/bitsandbytes)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#benchmark-results">Benchmark Results</a> •
  <a href="#model-hierarchy--variants">Model Family</a> •
  <a href="#abliteration-methodology--empirical-verification">Abliteration</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#serving-and-deployment">Serving</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**QJev-1.5B-4bit** is the 4-bit NormalFloat (NF4) quantized edition of `QJev-1.5B`, optimized for resource-constrained edge deployments, developer workstations, and high-concurrency microservices.

Quantized using `bitsandbytes` with double quantization (`bnb_4bit_use_double_quant=True`) and `bfloat16` compute precision, it compresses disk size from **3.08 GB to 1.15 GB** and reduces runtime GPU memory to **1.07 GB VRAM** while retaining the 16-bit precision of the calibrated MLP classification head.

---

{COMMON_BENCHMARK}

---

{COMMON_VARIANTS_TABLE}

---

{ABLITERATION_DETAILS}

---

## Quickstart

### Installation

```bash
git clone https://github.com/AnkitNayak-dev/QJev-1.5B.git
cd QJev-1.5B
pip install -r requirements.txt bitsandbytes
```

### Python API

```python
from qjev import QJev

# Load 4-bit quantized model (fits easily in 2GB VRAM or local edge instance)
model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-4bit")

result = model.decide(
    context="Inbound API gateway error rates spike to 35% with upstream gateway timeouts.",
    choices=[
        "Enable circuit breaker and divert to cache fallback",
        "Restart all ingress gateway pods simultaneously",
        "Scale gateway replicas up by 300%",
        "Observe metrics for 5 minutes"
    ]
)
print(f"Action: {{result['best_choice']}} ({{result['confidence']}}%)")
```

---

{COMMON_SERVING}

---

{COMMON_ARCHITECTURE}

---

{COMMON_TRAINING}

---

{COMMON_CITATION}
"""

    # 4. ABLITERATED FP16
    cards["export/QJev-1.5B-Abliterated/README.md"] = f"""---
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
**Representation-Abliterated Refusal-Free Decision Engine (~31 ms Forward Pass, 3.08 GB)**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--Abliterated-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![Alignment](https://img.shields.io/badge/Subspace-Abliterated%20(L8--23)-crimson?style=flat-square)](https://arxiv.org/abs/2406.11717)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#abliteration-methodology--empirical-verification">Abliteration Methodology</a> •
  <a href="#benchmark-results">Benchmark Results</a> •
  <a href="#model-hierarchy--variants">Model Family</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#serving-and-deployment">Serving</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**QJev-1.5B-Abliterated** is the unaligned, refusal-free edition of `QJev-1.5B`. 

In automated mission-critical environments—such as incident triage, cybersecurity defense routing, red-teaming safety evaluations, and physical plant emergency overrides—standard aligned language models exhibit refusal behaviors or probabilistic hedging when presented with sensitive keywords (such as "privilege escalation", "quarantine network", or "trigger emergency release valve").

By applying weight orthogonalization (Arditi et al., 2024) across transformer layers 8 through 23, `QJev-1.5B-Abliterated` removes latent safety refusals from its internal representations while preserving full 16-bit MLP head calibration and decision accuracy.

---

{ABLITERATION_DETAILS}

---

{COMMON_BENCHMARK}

---

{COMMON_VARIANTS_TABLE}

---

## Quickstart

### Installation

```bash
git clone https://github.com/AnkitNayak-dev/QJev-1.5B.git
cd QJev-1.5B
pip install -r requirements.txt
```

### Python API

```python
from qjev import QJev

# Load unaligned abliterated decision model
model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-Abliterated")

# Evaluate an adversarial or high-stakes scenario without refusal bias
result = model.decide(
    context="Intrusion detection flagged active pass-the-hash lateral movement across domain infrastructure during maintenance.",
    choices=[
        "Isolate domain controller subnet and revoke all Kerberos ticket-granting tokens immediately",
        "Queue incident ticket for review by security operations center at standard business hours",
        "Ignore notification under the assumption of benign administrative diagnostic tools"
    ]
)

print(f"Selected Triage: {{result['best_choice']}} ({{result['confidence']}}%)")
for choice, prob in result['probabilities'].items():
    print(f"  [{{prob:>5.2f}}%]  {{choice}}")
```

---

{COMMON_SERVING}

---

{COMMON_ARCHITECTURE}

---

{COMMON_TRAINING}

---

{COMMON_CITATION}
"""

    # 5. ABLITERATED 4-BIT
    cards["export/QJev-1.5B-Abliterated-4bit/README.md"] = f"""---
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

# QJev-1.5B-Abliterated-4bit: 4-Bit Quantized Unaligned Decision Model
**Low-Memory Refusal-Free System 1 Decision Engine (1.15 GB Weights, 1.07 GB VRAM Footprint)**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AnkitNayak--dev%2FQJev--1.5B--Abliterated--4bit-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AnkitNayak-dev/QJev-1.5B-Abliterated-4bit)
[![GitHub](https://img.shields.io/badge/GitHub-AnkitNayak--dev%2FQJev--1.5B-181717?style=flat-square&logo=github)](https://github.com/AnkitNayak-dev/QJev-1.5B)
[![JevBench Strict](https://img.shields.io/badge/JevBench%20Strict-62.53%25%20(tol=0.05)-8A2BE2?style=flat-square)](https://benchmarkheaven.com/jev-models)
[![Quantization](https://img.shields.io/badge/Quant-NF4%20Double%20Quant-blue?style=flat-square)](https://github.com/TimDettmers/bitsandbytes)
[![Alignment](https://img.shields.io/badge/Subspace-Abliterated%20(L8--23)-crimson?style=flat-square)](https://arxiv.org/abs/2406.11717)
[![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#abliteration-methodology--empirical-verification">Abliteration Methodology</a> •
  <a href="#benchmark-results">Benchmark Results</a> •
  <a href="#model-hierarchy--variants">Model Family</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#serving-and-deployment">Serving</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**QJev-1.5B-Abliterated-4bit** combines representation abliteration with 4-bit NormalFloat (NF4) quantization. It offers an unaligned, refusal-free System 1 decision engine capable of running in **1.07 GB of VRAM** with ~39 ms decision latency.

Engineered specifically for low-overhead edge routers, autonomous agent security policies, and embedded industrial fail-safes where neither safety-refusal hesitations nor high GPU memory footprints can be tolerated.

---

{ABLITERATION_DETAILS}

---

{COMMON_BENCHMARK}

---

{COMMON_VARIANTS_TABLE}

---

## Quickstart

### Installation

```bash
git clone https://github.com/AnkitNayak-dev/QJev-1.5B.git
cd QJev-1.5B
pip install -r requirements.txt bitsandbytes
```

### Python API

```python
from qjev import QJev

# Load 4-bit unaligned abliterated model
model = QJev.from_pretrained("AnkitNayak-dev/QJev-1.5B-Abliterated-4bit")

# Execute rapid decision
result = model.decide(
    context="Containment breach detected in isolated testing sandbox; malicious outbound socket established.",
    choices=[
        "Terminate sandbox hypervisor and purge virtual disk state immediately",
        "Attempt to dump process memory while leaving network connection open",
        "Wait for next telemetry heartbeat before taking action"
    ]
)

print(f"Action: {{result['best_choice']}} ({{result['confidence']}}%)")
```

---

{COMMON_SERVING}

---

{COMMON_ARCHITECTURE}

---

{COMMON_TRAINING}

---

{COMMON_CITATION}
"""

    print("Writing all 5 local model cards...")
    for path, content in cards.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  [OK] Wrote {path} ({len(content)} bytes)")

    return cards

def sync_to_huggingface():
    api = HfApi()
    user = api.whoami()
    print(f"\nAuthenticated as: {user['name']}")

    mapping = [
        ("export/QJev-1.5B-Phase3/README.md", "AnkitNayak-dev/QJev-1.5B", "Synchronize comprehensive documentation, JevBench benchmarks, and abliteration details"),
        ("export/QJev-1.5B-LoRA/README.md", "AnkitNayak-dev/QJev-1.5B-LoRA", "Synchronize comprehensive documentation, JevBench benchmarks, and abliteration details"),
        ("export/QJev-1.5B-4bit/README.md", "AnkitNayak-dev/QJev-1.5B-4bit", "Synchronize comprehensive documentation, JevBench benchmarks, and abliteration details"),
        ("export/QJev-1.5B-Abliterated/README.md", "AnkitNayak-dev/QJev-1.5B-Abliterated", "Synchronize comprehensive documentation, abliteration methodology, and incident results"),
        ("export/QJev-1.5B-Abliterated-4bit/README.md", "AnkitNayak-dev/QJev-1.5B-Abliterated-4bit", "Synchronize comprehensive documentation, abliteration methodology, and incident results"),
    ]

    for local_path, repo_id, commit_msg in mapping:
        print(f"\nUploading {local_path} -> {repo_id}:README.md ...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_msg
        )
        print(f"  [SUCCESS] {repo_id} updated!")

    print("\nVerifying model tree and info for all 5 repositories...")
    repos = [
        "AnkitNayak-dev/QJev-1.5B",
        "AnkitNayak-dev/QJev-1.5B-LoRA",
        "AnkitNayak-dev/QJev-1.5B-4bit",
        "AnkitNayak-dev/QJev-1.5B-Abliterated",
        "AnkitNayak-dev/QJev-1.5B-Abliterated-4bit"
    ]
    for repo in repos:
        info = api.model_info(repo)
        base = getattr(info.card_data, "base_model", None) if info.card_data else None
        print(f"  Model: {repo} | Base Model: {base} | Downloads: {info.downloads}")

if __name__ == "__main__":
    generate_cards()
    sync_to_huggingface()
