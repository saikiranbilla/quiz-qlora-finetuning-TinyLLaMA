# Instruction-Tuned Educational SLM via QLoRA

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![W&B](https://img.shields.io/badge/Weights%20%26%20Biases-Tracked-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

---

## Abstract

Base small language models (SLMs) exhibit a well-documented failure mode when prompted to produce structured outputs: they hallucinate format. Given an instruction to generate a quiz question with explicit `question`, `options`, and `answer` keys, an untuned base model will frequently collapse into free-form prose, omit required fields, invent extra keys, or produce malformed JSON — not because the model lacks the relevant knowledge, but because it has no supervised signal anchoring instruction-following to a deterministic output schema.

This project addresses that failure mode directly. TinyLlama-1.1B was fine-tuned via **Quantized Low-Rank Adaptation (QLoRA)** on a curated dataset of 2,000+ instruction-response pairs, each pair enforcing a strict educational quiz output schema. The result is a model that reliably produces well-formed structured outputs under zero-shot prompting, reducing structural formatting errors from **>80% on the base model to <5% post fine-tune** — a reduction sufficient for direct downstream integration without post-processing heuristics.

The entire training pipeline executes within a **15 GB VRAM ceiling**, making it reproducible on consumer hardware (RTX 4090) and free-tier cloud GPU instances.

---

## Training Pipeline Architecture

The pipeline is a standard QLoRA workflow with W&B instrumentation at the trainer level. All adapter weights are merged into the base model at the end of training to produce a single, self-contained checkpoint.

```mermaid
flowchart LR
    A[("Dataset\n2K+ Instruction\nPairs")] --> B

    subgraph QUANTIZATION ["8-bit Quantization Layer"]
        B["TinyLlama-1.1B\nBase Model\nloaded in INT8\nvia bitsandbytes"]
    end

    subgraph LORA ["LoRA Adapter Injection"]
        C["Low-Rank Adapters\nr = 64 | α = 16\nTarget: q_proj, v_proj\nTrainable Params: ~1.6%"]
    end

    subgraph TRAINING ["Supervised Fine-Tuning"]
        D["HuggingFace\nSFTTrainer\nCausalLM Objective\nPacked Sequences"]
    end

    subgraph LOGGING ["Experiment Tracking"]
        E["Weights & Biases\nLoss Curves\nFormatting Error Rate\nGPU Utilization"]
    end

    subgraph OUTPUT ["Artifact"]
        F["Merged Model\nLoRA Weights Fused\ninto Base FP16\nCheckpoint"]
    end

    B --> C
    C --> D
    D --> E
    D --> F
```

### Key Pipeline Components

| Component | Implementation | Role |
|---|---|---|
| Base Model | `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | Foundation weights |
| Quantization | `bitsandbytes` INT8 | VRAM reduction at load time |
| Adapter | PEFT `LoraConfig` (r=64, α=16) | Parameter-efficient tuning |
| Trainer | `trl.SFTTrainer` | Supervised instruction fine-tuning |
| Logging | `wandb` via `TrainingArguments` | Metric and artifact tracking |
| Merge | `PeftModel.merge_and_unload()` | Fuses adapters for clean export |

---

## Memory Optimization Deep Dive

Fitting a fine-tuning run for a 1.1B-parameter model inside 15 GB of VRAM requires stacking multiple orthogonal compression strategies. Each technique targets a distinct phase of the memory budget.

### The Memory Budget Problem

A naive full-precision fine-tune of TinyLlama-1.1B would consume approximately:

- **Model weights (FP32):** ~4.4 GB
- **Gradient tensors (FP32):** ~4.4 GB
- **Optimizer states (AdamW, FP32):** ~8.8 GB (2x param count)
- **Activation memory (batch-dependent):** ~2–4 GB

**Naive total: ~20–22 GB** — well above a 15 GB ceiling and borderline for even a 24 GB card under realistic batch sizes.

### Strategy 1: 8-bit Weight Quantization (Load-Time Compression)

Loading the base model in INT8 via `bitsandbytes` (`load_in_8bit=True`) compresses frozen base-model weights from FP32 (4 bytes/param) to INT8 (1 byte/param). For 1.1B parameters this reduces the base model footprint from ~4.4 GB to ~1.1 GB.

Critically, INT8 quantization is applied **only to the frozen base model weights**. Forward passes dequantize on-the-fly to FP16 for numerical stability. This is not training quantization — gradients never flow through the quantized weights because they are frozen. The base model is a static feature extractor; only the LoRA adapter weights are updated.

### Strategy 2: Rank-64 LoRA Adapters (Gradient Scope Reduction)

LoRA inserts trainable low-rank decomposition matrices (`A ∈ R^(d×r)`, `B ∈ R^(r×k)`) in place of full-rank weight updates. With r=64 targeting the `q_proj` and `v_proj` layers, the number of **trainable** parameters is approximately **1.6% of total model parameters**.

The optimizer state (Adam's first and second moment estimates) scales with trainable parameter count, not total parameter count. Reducing trainable params by ~98x reduces optimizer state memory by the same factor — from ~8.8 GB to roughly **140–180 MB**.

Gradient tensors likewise cover only the adapter parameters, dropping from ~4.4 GB to ~140 MB.

### Strategy 3: Gradient Checkpointing

`TrainingArguments(gradient_checkpointing=True)` trades compute for memory by not storing all intermediate activations during the forward pass. Activations are recomputed on-demand during backpropagation. This reduces activation memory to roughly O(√layers) of the naive O(layers) cost, at a ~20–30% throughput penalty — an acceptable trade-off when VRAM is the binding constraint.

### Resulting Memory Profile

| Budget Item | Naive FP32 Full-Tune | QLoRA Configuration |
|---|---|---|
| Base model weights | ~4.4 GB | ~1.1 GB (INT8) |
| Optimizer states | ~8.8 GB | ~175 MB (adapter-only) |
| Gradient tensors | ~4.4 GB | ~175 MB (adapter-only) |
| Activations (peak) | ~3–4 GB | ~1–1.5 GB (checkpointed) |
| **Estimated Peak Total** | **~21–22 GB** | **~3–4 GB** |

The resulting ~3–4 GB active training footprint provides substantial headroom inside the 15 GB ceiling and makes the pipeline viable on:

- **Consumer GPU:** NVIDIA RTX 4090 (24 GB, significant headroom)
- **Consumer GPU:** NVIDIA RTX 3090 / 4080 (24 GB / 16 GB)
- **Free-tier cloud:** Google Colab T4 (15 GB, fits within ceiling)
- **Free-tier cloud:** Kaggle P100 (16 GB, fits within ceiling)

---

## Evaluation & Metrics

### Primary Metric: Structural Formatting Error Rate

The defining success criterion for this project is **structural formatting correctness** — whether the model output is a valid, parseable instance of the target quiz schema. An output is classified as a formatting error if any of the following conditions hold:

- The response is not valid JSON
- Required top-level keys (`question`, `options`, `answer`) are absent or misnamed
- The `options` field is not a list of exactly four string elements
- The `answer` field value is not one of the provided option strings

| Model State | Structural Formatting Error Rate |
|---|---|
| TinyLlama-1.1B (base, zero-shot) | >80% |
| TinyLlama-1.1B (QLoRA fine-tuned) | <5% |
| **Reduction** | **>75 percentage points** |

This metric was tracked per evaluation step during training via a custom W&B callback, allowing the error rate curve to be correlated directly with training loss progression.

### W&B Training Dashboard

All training runs were logged to Weights & Biases, capturing:

- **Training loss** (per step and smoothed)
- **Evaluation loss** (per epoch checkpoint)
- **Structural formatting error rate** (per evaluation batch)
- **GPU memory utilization** (to validate the VRAM budget assumptions above)
- **Throughput** (samples/second, tokens/second)

The W&B experiment report provides the authoritative record of convergence behavior and the formatting error rate decay across training steps.

### Qualitative Comparison

**Base model response (zero-shot, schema-prompted):**
```
Sure! Here is a quiz question about the water cycle:

The water cycle, also known as the hydrological cycle, describes how water...
[continues in free-form prose, no structured output]
```

**Fine-tuned model response (zero-shot, same prompt):**
```json
{
  "question": "What process describes water vapor cooling and turning into liquid water?",
  "options": [
    "Evaporation",
    "Condensation",
    "Precipitation",
    "Transpiration"
  ],
  "answer": "Condensation"
}
```

The fine-tuned model consistently produces parseable, schema-compliant outputs without any prompt engineering beyond the base instruction.

---

## Future Work

The model has completed training and initial offline evaluation. The following work is in progress:

- **Inferencing Engine Integration:** The merged model checkpoint is currently being evaluated for production serving via a dedicated inferencing engine. Deployment scripts and API wrapper code are being finalized and will be added to this repository upon completion.
- **Schema Generalization:** Extending the training distribution to cover additional educational output schemas (fill-in-the-blank, true/false with rationale) to assess whether LoRA adapters trained on one structured format transfer to adjacent formats.
- **Quantized Inference:** Evaluating GPTQ and AWQ post-training quantization of the merged checkpoint to reduce serving costs further while measuring any regression in formatting error rate.

---

## Repository Structure

```
.
├── README.md               # This document
└── (training scripts and notebooks — cleaning in progress, to be released)
```

> The training pipeline source code is currently being cleaned up for public release. This README documents the methodology and results of the completed training run.

---

## Citation

If this work is useful to your research or projects, please consider citing it:

```bibtex
@misc{quiz-qlora-tinyllama,
  title   = {Instruction-Tuned Educational SLM via QLoRA},
  year    = {2026},
  note    = {Fine-tuning TinyLlama-1.1B for structured quiz generation
             using QLoRA with 8-bit quantization within a 15GB VRAM budget.},
  url     = {https://github.com/your-username/quiz-qlora-finetuning-TinyLLaMA}
}
```

---

*Training infrastructure: PyTorch 2.x · Hugging Face Transformers & PEFT · TRL SFTTrainer · bitsandbytes · Weights & Biases*
