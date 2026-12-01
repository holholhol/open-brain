---
license: apache-2.0
library_name: pytorch
language:
  - en
pipeline_tag: text-generation
tags:
  - transformer
  - byte-level
  - causal-lm
  - attention
  - rope
  - decoder-only
  - tiny-stories
  - pretrained-backbone
  - micro-language-model
  - sub-1m-parameters
model_name: MicroT-test1-1M-TinyStories
datasets:
  - roneneldan/TinyStories
metrics:
  - perplexity
---

<div align="center">

<img src="https://raw.githubusercontent.com/llaa33219/MicroMixer-4/refs/heads/main/logo-microt.svg" width="300" alt="MicroMixer-4 Logo"/>

# MicroT-test1-1M-TinyStories

<img src="https://img.shields.io/badge/Parameters-996%2C736-blue?style=for-the-badge&logo=python&logoColor=white&color=%23007BFF" alt="Parameters"/>
<img src="https://img.shields.io/badge/Architecture-Transformer-orange?style=for-the-badge&color=%23FF6600" alt="Architecture"/>
<img src="https://img.shields.io/badge/Stage-Pretrain-green?style=for-the-badge&color=%2300D620" alt="Pretrain"/>

<br/>
<br/>

<table>
<tr>
<td align="center" style="padding: 20px;">
<strong style="color: #FF6600; font-size: 1.2em;">Micro Transformer — Reference Baseline</strong><br/><em>Vanilla Attention • RoPE • Byte-Level • Decoder-Only</em>
</td>
</tr>
</table>

[![GitHub](https://img.shields.io/badge/GitHub-MicroMixer--4-blue?style=for-the-badge&logo=github&color=%23007BFF)](https://github.com/llaa33219/MicroMixer-4)

</div>

<div style="background: linear-gradient(135deg, #FF660022, #007BFF22); padding: 20px; border-radius: 10px; border-left: 4px solid #FF6600;">

## 📋 Overview

**MicroT-test1-1M-TinyStories** is a **996,736-parameter** vanilla decoder-only **transformer** — multi-head causal self-attention with RoPE — **pretrained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)** as part of the MicroMixer-4 **dataset-efficiency comparison study** ([analysis](https://github.com/llaa33219/MicroMixer-4/blob/main/DATASET_COMPARISON_ANALYSIS.md)). TinyStories is a corpus of ~200K short synthetic children's stories (GPT-3.5/4-generated, constrained grammar and vocabulary).

⚠️ This repo is **pretrain-only** — it is **NOT FMSP-fine-tuned**. TinyStories contains free-flowing prose with no `User:`/`Assistant:` dialogue markers, so the FMSP answer-only cross-entropy recipe does not apply (there is no answer region to isolate). What you get is the **raw pretrained backbone** (seed 42, V76 recipe, 3 epochs). It continues stories; it does not answer questions or follow instructions.

It is the registered attention-based reference baseline — a deliberately boring standard 2018–2020 transformer recipe (no flash attention, no SwiGLU, no ALiBi, no QKNorm, no sliding window, no MQA/GQA, no MoE). The 1M preset reproduces the champion recipe at its budget.

</div>

## 🏗️ Architecture

<div align="center">

```mermaid
graph TD
    A[Byte Input] --> B[Embed 256→128]
    B --> C[Transformer Block × 5]
    C --> D[RMSNorm]
    D --> E[LM Head Tied with Embed]
    E --> F[Byte Output]

    subgraph "Transformer Block (pre-norm)"
        X[Input 128] --> N1[RMSNorm]
        N1 --> AT["MHA 8 heads × d_head 16<br/>RoPE θ=10000 on q,k · causal SDPA"]
        AT --> R1[+ residual]
        R1 --> N2[RMSNorm]
        N2 --> MLP["GELU MLP 128→496→128"]
        MLP --> R2[+ residual]
    end

    style A fill:#007BFF,color:#fff
    style F fill:#00D620,color:#fff
    style AT fill:#FF6600,color:#fff
```

</div>

### Model Configuration

<table>
<tr>
<th style="background-color: #FF6600; color: white;">Parameter</th>
<th style="background-color: #007BFF; color: white;">Value</th>
</tr>
<tr><td>Hidden Dimension (d_model)</td><td><code>128</code></td></tr>
<tr><td>Attention Heads</td><td><code>8</code> (d_head = <code>16</code> at every size)</td></tr>
<tr><td>Number of Blocks</td><td><code>5</code></td></tr>
<tr><td>FFN Hidden</td><td><code>496</code></td></tr>
<tr><td>Position Encoding</td><td>RoPE θ=10000 on q/k only (non-persistent buffers)</td></tr>
<tr><td>Attention</td><td>Causal MHA via <code>F.scaled_dot_product_attention(is_causal=True)</code></td></tr>
<tr><td>Activation</td><td><code>GELU</code></td></tr>
<tr><td>Biases</td><td><b>None</b> — no bias parameters anywhere</td></tr>
<tr><td>Normalization</td><td><code>RMSNorm</code> (pre-norm)</td></tr>
<tr><td>Max Sequence Length</td><td><code>1024</code></td></tr>
<tr><td>Vocabulary Size</td><td><code>256</code> (byte-level)</td></tr>
<tr><td>Output Head</td><td>Tied with input embedding</td></tr>
</table>

### Core Components

```
┌──────────────────────────────────────────────┐
│         Transformer Block (×5)               │
│  h = h + MHA(RMSNorm(h))    # RoPE q/k, causal│
│  h = h + MLP(RMSNorm(h))    # GELU d→ffn→d   │
│  no biases, no flash, no tricks — vanilla     │
└──────────────────────────────────────────────┘
```

The d_head=16 contract is hard-asserted across all six sizes so that attention-head behavior is comparable at every budget and never confounds the memorization measurements.

---

## 🎯 Generation Examples

<div style="background-color: #FF050515; padding: 15px; border-radius: 8px; border-left: 4px solid #FF6600;">

**Story-continuation probes** (raw text — no `User:/Assistant:` prefix, since TinyStories is a plain LM; greedy decoding, `repetition_penalty=1.2`, `no_repeat_ngram_size=4`, `max_new_tokens=200`):

```
[Prompt] Once upon a time, there was a little girl named Lily.
[Output] She loved to play outside in the sunshine. One day, she saw a big box of colorful flowers on th…
```

<sub>coherent — on-topic story continuation in the TinyStories register</sub>

```
[Prompt] One day, a boy named Tom found a big red balloon.
[Output] He was very happy and started to play with it. He played with the balloon all day long. Tom was…
```

<sub>coherent — on-topic story continuation in the TinyStories register</sub>

```
[Prompt] The sun was shining and the birds were singing.
[Output] The sun was shining and the sky was so beautiful. The sun was shining and the sky was so bright…
```

<sub>drifts — starts as story but falls into a repetitive loop</sub>

```
[Prompt] A little dog ran into the garden and saw
[Output] a big bush with a big smile on its face. He wanted to see what was inside the bush, so he asked…
```

<sub>coherent — on-topic story continuation in the TinyStories register</sub>


</div>

---

## 📊 Results

<div style="background-color: #FF660015; padding: 15px; border-radius: 8px; border-left: 4px solid #FF6600;">

### Pretraining (TinyStories, V76 recipe, 3 epochs)

| Metric | 1 ep | 2 ep | 3 ep |
|--------|------|------|------|
| Val PPL | 1.86 | 1.79 | **1.69** |

AdamW lr 3e-3 · WSD (warmup 500) · wd 0.01 · bs 16 · seq 1024 · seed 42 · plain CE on non-pad bytes.

### MicroT-test1 TinyStories family (pretrain-only, all sizes)

| Size | Params | 3ep Val PPL |
|------|--------|------------|
| **1M** | 996,736 | **1.69** |
| 500K | 498,528 | **1.79** |
| 300K | 297,680 | **1.90** |
| 100K | 97,872 | **2.28** |
| 50K | 49,888 | **2.60** |
| 10K | 9,808 | **4.31** |

<sub>Pretrain-only family — FMSP-based axes (chatter fluency, full-988 EM, q-relevance, OOD, unanswerable fabrication) are N/A: TinyStories has no `User:/Assistant:` markers, so the answer-only-CE recipe does not apply.</sub>

</div>

---

## 📚 Training Data

<div style="background-color: #00D62015; padding: 15px; border-radius: 8px; border-left: 4px solid #00D620;">

1. **Pretraining**: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — synthetic short stories generated by GPT-3.5/4 with a constrained vocabulary and simple grammar, ~200K stories sampled, flattened to 1024-byte sequences, 3 epochs. No `User:/Assistant:` dialogue structure.

</div>

---

## 🔧 Usage

### Files in this repository
- `epoch_{0,1,2}.safetensors` — per-epoch pretrained backbone weights (pickle-free safetensors). **`epoch_2.safetensors` is the final (3rd-epoch) checkpoint.** No FMSP adapter — this is the plain backbone.

### Load and generate (local clone)

```python
import torch
from safetensors.torch import load_file
from src.model_v88_transformer import MicroMixerV88Transformer, v88_transformer_1m
from src.tokenizer import ByteTokenizer

# Clone the code repository first:
# git clone https://github.com/llaa33219/MicroMixer-4.git && cd MicroMixer-4

cfg = v88_transformer_1m()
model = MicroMixerV88Transformer(cfg)                         # plain backbone — NO attach_adapter (pretrain-only)
model.load_state_dict(load_file("epoch_2.safetensors"), strict=True)
model.eval()

tok = ByteTokenizer()
prompt = "Once upon a time, there was a little girl named Lily."
ids = tok.encode(prompt)
if ids and ids[-1] == tok.eos_token_id:
    ids = ids[:-1]                       # ByteTokenizer appends EOS; the prompt must end open
ids = torch.tensor([ids])
with torch.no_grad():
    out = model.generate(
        ids, max_new_tokens=200,
        temperature=0.0,                 # greedy
        repetition_penalty=1.2,
        no_repeat_ngram_size=4,
        eos_token_id=tok.eos_token_id,
    )
print(prompt + tok.decode(out[0].tolist()[len(ids):]))
```

> Note the differences from the FMSP cards: (1) **no `attach_adapter`** — the backbone is loaded
> as-is; (2) the prompt is **raw story text**, not the `User: …\n\nAssistant: ` dialogue format.

### Load from Hugging Face Hub (no clone of the weights needed)

```python
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from src.model_v88_transformer import MicroMixerV88Transformer, v88_transformer_1m

REPO = "llaa33219/MicroT-test1-1M-TinyStories"

cfg = v88_transformer_1m()
model = MicroMixerV88Transformer(cfg)
model.load_state_dict(
    load_file(hf_hub_download(REPO, "epoch_2.safetensors")), strict=True)
model.eval()
# ... continue a story as above
```

---

## ⚠️ Limitations

<div style="background-color: #FF050515; padding: 15px; border-radius: 8px; border-left: 4px solid #FF0505;">

| Limitation | Description |
|------------|-------------|
| **Pretrain-only — no instruction/QA ability** | Not FMSP-fine-tuned; it only continues TinyStories-style prose. It cannot answer questions or follow instructions. |
| **Micro parameters** | 996,736 parameters; capacity is the binding constraint |
| **Knows only TinyStories** | Distribution is synthetic children's stories; no real-world knowledge |
| **Byte-level noise** | 256-vocab byte tokenizer; PPL not comparable to BPE baselines |
| **Research use only** | Architecture/pretraining research artifact, not a production model |

</div>

---

## 🧬 Context

This is the **1M** TinyStories-pretrained arm of the **dataset-efficiency comparison study** in the [MicroMixer-4](https://github.com/llaa33219/MicroMixer-4) project — the pretrain-only third corpus alongside the UltraChat and SmolTalk2 FMSP arms (TinyStories is excluded from the FMSP/eval battery because it has no `User:/Assistant:` markers). Sibling repos: `llaa33219/{MicroMixer-4,MicroT-test1}-{1M..10K}-TinyStories`, plus the UltraChat/SmolTalk2 arms `…-{UltraChat,SmolTalk2}` and the discord-pretrained baselines `llaa33219/{MicroMixer-4,MicroT-test1}-{1M..10K}`. Full analysis: [DATASET_COMPARISON_ANALYSIS.md](https://github.com/llaa33219/MicroMixer-4/blob/main/DATASET_COMPARISON_ANALYSIS.md).

---

<div align="center">

[![GitHub](https://img.shields.io/badge/Back_to_Repository-MicroMixer--4-blue?style=for-the-badge&logo=github&color=%23007BFF)](https://github.com/llaa33219/MicroMixer-4)

<sub>Part of the <a href="https://github.com/llaa33219/MicroMixer-4">MicroMixer-4</a> research project — V88 transformer reference (MicroT-test1), 1M preset, TinyStories pretraining (pretrain-only)</sub>

</div>
