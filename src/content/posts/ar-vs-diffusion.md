---
title: "Autoregressive vs. Diffusion Language Models: One Transformer, Two Objectives"
author: Ming Gao
pubDatetime: 2026-12-20T09:00:00-08:00
status: draft
tags:
  - language-models
  - diffusion
  - autoregressive
  - transformers
description: "A compute-matched comparison of the autoregressive and diffusion character models from tiny-diffusion on Tiny Shakespeare."
---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/ar-vs-diffusion-colab.ipynb)

> [!NOTE]
> This post is a draft. The harness and Colab notebook are ready; the T4 training runs are pending, so the results section will be filled in after they finish.

Autoregressive (AR) and diffusion language models are often compared as if they were different architectures. They do not have to be. The [tiny-diffusion](https://github.com/nathanrs/tiny-diffusion) project shows this cleanly: a small GPT and a masked diffusion model share almost all of their code on Tiny Shakespeare. This post adds a simple, compute-matched comparison on top of it.

The backbone, tokenizer, data, optimizer, and sampling algorithms come from tiny-diffusion v2.0.0 (MIT license). The [Colab notebook](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/ar-vs-diffusion-colab.ipynb) runs the whole comparison on one GPU, and the code lives in [`experiments/ar-vs-diffusion/`](https://github.com/ming6ao/ming6ao.github.io/tree/main/experiments/ar-vs-diffusion).

## One backbone, two objectives

Both models are a six-layer, 384-wide, six-head character transformer with RoPE, QK RMSNorm, a squared-ReLU MLP, and about 10.7 million parameters. They share the same 66-symbol vocabulary, the same initialization for a given seed, and the same Tiny Shakespeare data.

Only three things change:

|               | Autoregressive                                 | Diffusion                                           |
| ------------- | ---------------------------------------------- | --------------------------------------------------- |
| Attention     | Causal                                         | Bidirectional                                       |
| Training loss | Next-character cross-entropy at every position | Cross-entropy only on masked characters             |
| Sampling      | One character at a time, left to right         | Fill a masked block in confidence-threshold batches |

The diffusion model is tiny-diffusion's simple masked objective. For each training sequence it samples a mask rate $t$ uniformly from $[0, 1]$, masks each character independently with probability $t$, and trains on the masked positions. It is a masked-token denoising objective, not the $1/t$-weighted MDLM bound, and its loss is not directly comparable to AR's next-token loss.

The important training difference is supervision. AR gets a loss-bearing target at every position. Diffusion gets a loss at every position only with probability $t$; with $t \sim U[0,1]$, about half the characters contribute to the loss on average. Every step still runs the full 256-character block through the transformer, so the two objectives do almost the same forward and backward work per step even though diffusion uses fewer targets.

Generation is different in a way training is not. AR is parallel during training but sequential at sampling time, one forward pass per character. Diffusion refines a whole masked block in parallel: positions above a confidence threshold are filled at each step, and the rest stay masked. That can produce several characters per forward pass, but it has no causal KV cache and may need several passes to finish a block.

## What "matched" means here

tiny-diffusion's default recipe trains AR for 5,000 steps and diffusion for 10,000. The extra diffusion steps roughly equalize the number of loss-bearing characters, but not the training compute: the diffusion run processes twice as many blocks through the network. It is an equal-supervision recipe, not a compute-matched one.

The notebook supports both views:

- **Upstream recipe:** 5,000 AR steps versus 10,000 diffusion steps.
- **Matched compute:** both arms train to the same step cap (10,000 by default), and accuracy is plotted against cumulative model FLOPs and against training-step time.

The evaluation is also shared. The dataset is split into disjoint train, validation, and test regions. Both models answer the same next-character question on fixed test windows: given the same 255 real characters and nothing to the right, predict the next character. AR reads the prefix; diffusion reads the prefix followed by one mask token. Diffusion's native masked-denoising accuracy is reported separately because the prefix-only question does not test its ability to use right-hand context.

For compute efficiency, the harness counts model FLOPs in the transformer and output head, including active attention entries, forward plus backward. Evaluation, checkpointing, and sampling are excluded from the step timer. MFU is model FLOPs divided by training-step time times the GPU's peak throughput, using FP16 on a T4 (65 TFLOPS). One step of the diffusion model costs about 5% more FLOPs than one AR step in this setup because its attention is bidirectional; the comparison uses measured FLOPs rather than assuming equal-cost steps.

## Results

Pending the T4 runs. The notebook prints the final validation and test accuracy, MFU, step time, peak memory, the accuracy-versus-compute and accuracy-versus-time curves, and sample generations. I will add the table and plot here once the runs finish.

## Limits

This is one small character-level dataset and one 10.7 million-parameter model. The common accuracy is a prefix-only next-character question, so it does not capture diffusion's possible advantage on infilling. Sampling uses tiny-diffusion's threshold rule, and the AR sampler in the notebook has no KV cache, so its generation timing is not a serving benchmark. The comparison is meant to isolate the training objectives at a scale that fits in a Colab notebook.
