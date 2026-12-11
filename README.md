# Quot-1B

Pretraining and scaling log for **Quot-1B**, a sparse-MoA language model built on **QFN (Quotient Flow Network)** and trained with **DeepSGD**.

> Code and weights are kept private. This repository publishes architecture specs, training/validation metrics (`metrics.jsonl`), loss curves, and evaluation results.

## Architecture
- **Backbone:** QFN (attention-free, $O(T)$ linear sequence scaling, length-agnostic at inference, 50% shifted causal tiling with `chunk_size=128`, `shift=64`)
- **Parameters:** `1.007B` total (`67.8M` shared + `939.5M` experts), **`302.7M` active / token**
- **Dimensions:** `d_model=1024`, `n_layers=16`, `num_attractors=32`, `expert_hidden=3584`
- **Routing:** Sparse-MoA (`8` experts/layer, `top_k=2`, `expert_stride=2048`)
- **Vocab / Context:** `32,768` vocab, `4096` training context
- **Optimizer:** DeepSGD (single momentum state, row-wise normalized updates, FP32 master state + stochastic BF16 expert updates)

## Dataset Mix (140B-token corpus)
Curated multi-source pretraining mix: `DCLM`, `FineWeb-Edu`, `Cosmopedia`, `The Stack (dedup)`, `FineMath`, `OpenThoughts3`, `GeneralThought`, and `UltraChat`.

## Roadmap
- [x] Architecture & single-GPU trainer validation (zero-NaN, 100% resident expert cache, balanced routing)
- [ ] Full 140B-token pretraining run (`metrics.jsonl` + loss/perplexity curves)
- [ ] Long-context extrapolation evals (`4k -> 32k+`)
- [ ] Post-training (SFT + verifiable-reward GRPO for `<think>` reasoning)
