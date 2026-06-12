# MoE Systems Optimization: KV Cache Compression & Expert Routing Analysis

> End-to-end profiling and optimization of a sparse Mixture-of-Experts LLM —
> covering expert routing, KV cache eviction strategies, fused GPU kernels,
> multi-node communication, and dynamic load balancing during fine-tuning.

**Model**: [`allenai/OLMoE-1B-7B-0924-Instruct`](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct)
— 1B active / 7B total params · 64 experts · top-8 routing · all-MoE architecture

---

## Contents

| # | Section | What it covers |
|---|---|---|
| 1 | Setup | Dependencies, device detection |
| 2 | Load model | Architecture inspection |
| 3 | Expert routing analysis | Load distribution, entropy, domain separation |
| 4 | Token routing visualisation | Per-token expert assignment heatmap |
| 5 | JSD domain separation | Jensen-Shannon divergence by layer |
| 6 | KV cache classes | StreamingLLM, H2O, Entropy-Guided implementations |
| 7 | Cache benchmark | Memory & latency comparison |
| 8 | Cache stress test | Quality vs memory (ROUGE-1) on long context |
| 9 | Attention entropy profiler | Router entropy during CoT decoding |
| 10 | Fused router kernel | Triton vs unfused PyTorch benchmark |
| 11 | NCCL topology-aware all-to-all | Multi-node communication simulation |
| 12 | GSM8K benchmark | Accuracy × memory × latency |
| 13 | GRPO expert reassignment | Dynamic GPU placement during fine-tuning |

---

## Key Results

### Expert Routing

- **Severe load imbalance**: 37 of 64 experts receive < 1% of token traffic at the mid layer despite an auxiliary loss penalty (coef = 0.01)
- **Load CV = 1.235** at the mid layer — a handful of experts handle the vast majority of computation
- **Domain specialisation**: OLMoE separates inputs into two routing clusters — *structured/symbolic* (Python, math, JSON) and *natural language* (prose)

| Domain pair | Mean JSD | Interpretation |
|---|---|---|
| Prose ↔ JSON | 0.647 | Near-orthogonal routing |
| Python ↔ Prose | 0.629 | Near-orthogonal routing |
| Python ↔ Math | 0.303 | Similar routing (both symbolic) |
| Python ↔ JSON | 0.312 | Similar routing (both structured) |

- **Routing entropy drops from ~4.0 → ~3.4** nats across layers; later layers specialise more aggressively
- **Peak domain separation at layer 13** (second-to-last layer)

---

### KV Cache Compression

Three eviction strategies benchmarked against a full `DynamicCache` baseline at a 128-token budget:

| Strategy | Policy | Memory | Latency |
|---|---|---|---|
| Baseline | No eviction | 37.7 MB | 12.9s |
| StreamingLLM | Keep first 4 sinks + last N tokens | 16.8 MB | 13.5s |
| H2O | Keep top-N by key-norm score | 16.8 MB | 12.8s |
| Entropy-Guided | Evict lowest-scored, protect sinks + 4 recent | 16.8 MB | 8.4s |

All three strategies achieve **2.2× memory reduction** at this budget.

**Single-shot prefill eviction finding**: on long prompts, all score-based strategies collapse to identical recency-based behaviour because no attention scores exist at prefill time. Quality is determined entirely by budget size, not strategy:

| Budget | ROUGE-1 vs Baseline | Memory |
|---|---|---|
| 64 tokens | 0.223 | 8.4 MB |
| 128 tokens | 0.242 | 16.8 MB |

**GSM8K accuracy is preserved**: all methods maintain 52% accuracy at budget=256 with no degradation.

---

### Fused Router Kernel (Triton)

The standard routing pipeline launches three separate CUDA kernels (matmul → softmax → top-k). A fused Triton kernel combines them into one pass.

| Config | Unfused | Fused | Speedup |
|---|---|---|---|
| B=1, S=64 | 600 μs | 398 μs | **1.51×** |
| B=4, S=64 | 569 μs | 398 μs | **1.43×** |
| B=4, S=256 | 497 μs | 815 μs | 0.61× |
| B=8, S=512 | 557 μs | 3190 μs | 0.17× |
| B=32, S=512 | 2274 μs | 12913 μs | 0.18× |

Fusion is beneficial only at small batch sizes where kernel launch overhead dominates. At production batch sizes (B≥8), cuBLAS + PyTorch's optimised kernels outperform the hand-written Triton implementation due to superior memory tiling.

---

### NCCL Topology-Aware All-to-All

Simulated on a 2-node × 4-GPU topology (NVLink @ 600 GB/s intra-node, InfiniBand @ 50 GB/s inter-node), 4096 tokens × hidden=2048 × bf16 (~17 MB payload):

| Metric | Naive | Topology-Aware |
|---|---|---|
| Mean latency | 1.806 ms | 1.528 ms |
| P99 latency | 1.915 ms | 1.659 ms |
| Mean speedup | — | **1.18×** |
| Inter-node transfers | 2077 | 1144 (**−44.9%**) |

Topology-aware routing reroutes 45% of slow cross-node transfers to fast intra-node links, reducing the all-to-all critical path time by 18%.

---

### Dynamic Expert Placement During GRPO

A load monitor tracks per-expert token fractions during rollouts and triggers GPU reassignment when load imbalance (CV) exceeds 0.20. The greedy reassignment algorithm places the heaviest experts on the least-loaded GPUs.

On the simulated workload (short math prompts), CV remained below 0.11 throughout — no rebalancing was triggered. The infrastructure correctly monitors and responds when imbalance crosses threshold; diverse long-form prompts in real training would trigger it.

---

## Setup

```bash
pip install transformers>=4.51 torch accelerate datasets \
            matplotlib seaborn tqdm scipy rouge-score triton
```

A CUDA GPU is required. The notebook was developed and tested on a **Tesla T4** (16 GB). Full execution takes approximately 30–40 minutes including model download.

The model (~14 GB) is downloaded automatically from HuggingFace on first run.

---

## Notebook Structure

```
moe_optimization_complete.ipynb   # main notebook
README.md                         # this file
```

---

## References

- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)
- [StreamingLLM: Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference](https://arxiv.org/abs/2306.14048)
- [FlashAttention-2: Faster Attention with Better Parallelism](https://arxiv.org/abs/2307.08691)
- [GRPO: Group Relative Policy Optimisation](https://arxiv.org/abs/2402.03300)
- [Triton: An Intermediate Language for GPU Kernels](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)