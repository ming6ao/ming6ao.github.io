---
title: "Diffusion Language Models, Gently: Masks, Timesteps, and Conditioning"
author: Ming Gao
pubDatetime: 2026-12-20T09:00:00-08:00
status: draft
tags:
  - language-models
  - diffusion
  - autoregressive
  - transformers
description: "A gentle, visual introduction to masked diffusion language models: how timesteps and conditioning work, how they differ from autoregressive GPTs, and what those differences mean for training and sampling."
---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ming6ao/ming6ao.github.io/blob/main/notebooks/ar-vs-diffusion-colab.ipynb)

> [!NOTE]
> This post is a draft. The T4 training runs are pending, so the results section will be filled in after they finish.

Autoregressive (AR) language models are easy to picture: read left to right and predict the next character. Diffusion language models take a different route. They damage text on purpose, learn to clean it up, and generate by reversing that damage step by step.

This post introduces masked diffusion gently: what gets corrupted, what a timestep means, and how conditioning steers generation. Then it compares diffusion with a GPT that shares the same transformer backbone.

## Diffusion in one picture

Most diffusion models define a fixed **corruption process** that gradually destroys clean data. A neural network learns to undo one level of that damage. Images often use Gaussian noise; for text, a simple choice is to replace tokens with a mask symbol.

![Three stages of a masked-diffusion training step on the block "to be or". Clean characters are corrupted with mask rate t equals 0.4, producing masks where spaces and "o" were. A bidirectional transformer reads the corrupted block. Cross-entropy loss is computed only at the three masked positions, while the visible characters serve as context.](/images/diffusion/training-step.svg)

_Figure 1. A masked-diffusion training step. The corruption process is fixed; only the denoising prediction is learned._

The model predicts the clean token at every position but is scored only where the input was masked. Visible characters are free context. To generate, start with masks, commit some predictions, and run the model again on the partially cleaned block.

This is **masked diffusion**, the objective used by [tiny-diffusion](https://github.com/nathanrs/tiny-diffusion). It resembles masked language modeling, but generation takes multiple denoising passes rather than one fill-in-the-blank step.

## Timesteps: how much damage is there?

A diffusion model must handle many corruption levels. Small timesteps are nearly clean; large timesteps hide most of the input. For masked text, the timestep becomes a **mask rate**.

![The same twelve-character block "to be or not" at three mask rates. At t equals 0.25, three characters are masked; at t equals 0.5, six are masked; at t equals 0.75, nine are masked. Callouts explain that one mask rate is sampled per training sequence and is not passed to this transformer, whereas other diffusion models often condition on a timestep embedding.](/images/diffusion/timesteps.svg)

_Figure 2. In this masked diffusion model, a timestep is a mask rate. Higher values hide more characters and make the denoising problem harder._

In continuous diffusion, the timestep $t$ indexes a noise schedule. A denoiser often receives an embedding of $t$, or uses it to modulate layer activations, so it knows how much cleanup is needed.

Masked diffusion replaces the schedule with a mask probability. For each training sequence, tiny-diffusion draws a mask rate $t \sim U[0, 1]$, masks each character independently with probability $t$, runs the transformer, and applies cross-entropy only at masked positions:

$$
\mathcal{L} =
\frac{\sum_i m_i \, \mathrm{CE}\!\left(f_\theta(\tilde{x})_i,\, x_i\right)}
     {\sum_i m_i}.
$$

Here $x$ is the clean sequence, $m$ is the binary mask, and $\tilde{x}$ is the corrupted input. In this model, $t$ is **not** passed to the transformer. There is no timestep embedding; the visible mask pattern itself tells the network how corrupted the block is.

## Conditioning: what guides the cleanup?

Two kinds of conditioning are often conflated.

**Corruption level.** A timestep embedding tells the model whether to clean up a little or a lot. Here the mask pattern carries that information implicitly. Other diffusion systems supply the timestep through an embedding, adaptive normalization, or a schedule-aware architecture.

**Content.** During sampling, tiny-diffusion clamps a prompt at the start of the block and masks the continuation. The prompt stays fixed at every pass, so cleanup is conditioned on that prefix. Fixing characters in the middle would similarly turn it into an infilling model. Other systems may add class labels, separate text encoders, or classifier-free guidance; here the condition is simply the visible characters in the same block.

![A schematic denoising trace for the fixed prompt "to be or " and a nine-character masked continuation. At the start all nine positions are masked. Pass one commits four confident characters, pass two commits four more, and pass three commits the final character. Blue prompt tiles never change, amber dashed tiles are still masked, green tiles were filled on the current pass, and teal tiles were filled on earlier passes.](/images/diffusion/denoising-trace.svg)

_Figure 3. Confidence-threshold denoising with a clamped prompt. The characters in this schematic are illustrative, not model output._

On each pass, the model predicts every masked position at once. The sampler scores top-$k$ candidates, commits positions above a confidence threshold (or at least the most confident one), and repeats. Order is not fixed left to right: easy characters may be filled first, and the number of passes varies.

## What changes inside the transformer?

Both models are the same six-layer, 384-wide, six-head character transformer with about 10.7 million parameters, RoPE positions, QK RMSNorm, a squared-ReLU MLP, and untied input and output embeddings. Only two switches differ.

![Both models share token embeddings, RoPE, six transformer blocks, and an output head. The autoregressive GPT uses causal lower-triangular attention and computes next-character loss at all six positions. Masked diffusion uses full bidirectional attention and computes loss only at the two masked positions; it samples by committing confident masked positions and repeating.](/images/diffusion/two-objectives.svg)

_Figure 4. The architecture is shared. Causality and where the loss is applied account for the difference between the two models._

**Attention mask.** GPT uses causal attention: each position sees only itself and positions to its left. Masked diffusion uses full bidirectional attention, so a masked position can read visible characters on both sides. In code, the difference is a single `is_causal` switch in scaled dot-product attention.

**Loss mask.** GPT applies next-character cross-entropy at every position and blocks the reserved mask symbol from its softmax. Diffusion predicts a clean character at every position too, but applies cross-entropy only where the input was masked. With $t \sim U[0, 1]$, roughly half the characters contribute to the loss on average, although the full block still passes through the transformer every step.

In short, GPT learns $p(x_i \mid x_{<i})$: the future is always hidden. Diffusion learns $p(x_i \mid x_{\text{visible}})$, where the visible set may include both sides. Diffusion therefore learns to fill gaps, at the cost of sparser supervision per block. Its loss is not comparable to GPT's next-token loss.

## What this means for performance and accuracy

|                         | Autoregressive GPT                       | Masked diffusion                                                      | What it means                                                                                    |
| ----------------------- | ---------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Attention               | Causal                                   | Bidirectional                                                         | Diffusion can use both sides; full attention does more work per layer.                           |
| Training target         | Next character at every position         | Clean character at masked positions only                              | Diffusion supervises fewer tokens per block on average but still processes the whole block.      |
| Training FLOPs per step | Baseline                                 | About 5% more in this setup                                           | More attention entries are active, though projections dominate the step.                         |
| Sampling                | One forward pass per generated character | Several passes over a block; many positions can be committed per pass | Diffusion can parallelize within a block, but pass count varies and there is no causal KV cache. |
| Natural strength        | Fluent left-to-right continuation        | Filling gaps and revising with two-sided context                      | The best objective depends on the task, not just on architecture.                                |

**Training cost.** One step costs about the same: both models process the same 256-character block through the same transformer. Diffusion is roughly 5% more expensive in model FLOPs here because bidirectional attention activates more entries. The bigger difference is supervision. Diffusion receives gradients only on masked slots, so doubling its steps would roughly match the number of loss-bearing characters while also doubling the full transformer passes.

**Sampling and strengths.** AR generates one character per forward pass and uses a KV cache in production; the AR sampler here omits one. Diffusion can commit many positions in parallel but needs a variable number of full-block passes and has no causal KV cache. Bidirectional context helps infilling. For open-ended continuation, diffusion must commit guesses and then condition on them, so early commitments can steer later ones. GPT never conditions on future guesses within the same block.

**Accuracy.** The shared metric asks both models to predict the next character from 255 real prefix characters. GPT reads the prefix; diffusion reads it followed by one mask. It is a fair common probe, but it is prefix-only and does not test right-hand context or infilling. Diffusion's native masked-denoising accuracy is a separate diagnostic, not a head-to-head score.

## Results

Pending the T4 runs. The tables and plots will be added once the 2,000-step runs finish.

## Limits

This is one small character-level dataset and one 10.7-million-parameter model. The common metric is prefix-only, the diffusion sampler uses a simple confidence threshold, and the AR sampler has no KV cache. It isolates the training objectives at a scale that fits in a browser tab, not a verdict on diffusion versus autoregressive models at large scale.

## Credits

Backbone, tokenizer, Tiny Shakespeare setup, and sampling algorithms are adapted from [nathanrs/tiny-diffusion](https://github.com/nathanrs/tiny-diffusion).
