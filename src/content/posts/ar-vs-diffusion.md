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
> This post is a draft. The editable notebook is ready; the T4 training runs are pending, so the results section will be filled in after they finish.

Autoregressive language models are easy to picture: read left to right and predict the next character. Diffusion language models ask a different question. Instead of always continuing a prefix, they start from text that has been deliberately damaged and learn to clean it up. Generation is the same idea in reverse: begin with damaged text and refine it step by step.

This post is a visual introduction to how that works. It starts with a simple masked diffusion model, explains what timesteps and conditioning mean, and then compares it with a GPT that shares the same transformer backbone. Finally, it describes a small Tiny Shakespeare experiment and what its measurements can, and cannot, tell us.

## Diffusion in one picture

Most diffusion models define a fixed **corruption process**. It takes clean data and gradually hides or destroys it. A neural network is then trained to undo one level of that corruption. In image diffusion, the damage is usually Gaussian noise added in small amounts. For text, a simple and effective choice is to replace tokens with a mask symbol.

![Three stages of a masked-diffusion training step on the block "to be or". Clean characters are corrupted with mask rate t equals 0.4, producing masks where spaces and "o" were. A bidirectional transformer reads the corrupted block. Cross-entropy loss is computed only at the three masked positions, while the visible characters serve as context.](/images/diffusion/training-step.svg)

_Figure 1. A masked-diffusion training step. The corruption process is fixed; only the denoising prediction is learned._

The model sees the corrupted block, predicts the clean token at every position, and is scored only where the input was masked. Visible characters are free context. Repeatedly applying that cleanup is what generates text: begin with a block of masks, commit some predictions, and run the model again on the partially cleaned block.

This is **masked diffusion**, the objective used by [tiny-diffusion](https://github.com/nathanrs/tiny-diffusion). It is related to masked language modeling, but generation is not a single fill-in-the-blank pass. The model starts from an almost entirely masked sequence and denoises it over multiple passes.

## Timesteps: how much damage is there?

A diffusion model needs to handle many corruption levels. At a small timestep, almost everything is visible and the task is easy. At a large timestep, most of the input is gone and the model must rely on whatever context remains. Figure 2 shows this idea for text, where the corruption level becomes a **mask rate**.

![The same twelve-character block "to be or not" at three mask rates. At t equals 0.25, three characters are masked; at t equals 0.5, six are masked; at t equals 0.75, nine are masked. Callouts explain that one mask rate is sampled per training sequence and is not passed to this transformer, whereas other diffusion models often condition on a timestep embedding.](/images/diffusion/timesteps.svg)

_Figure 2. In this masked diffusion model, a timestep is a mask rate. Higher values hide more characters and make the denoising problem harder._

In continuous diffusion, the timestep $t$ indexes the noise schedule. A denoiser often receives an embedding of $t$, or uses it to scale and shift layer activations, so it knows whether it is being asked to clean up a lightly noisy sample or an almost pure noise sample.

Masked diffusion compresses the schedule into a mask probability. For each training sequence, tiny-diffusion does four things:

1. Draw a mask rate $t \sim U[0, 1]$ for the whole sequence.
2. Independently replace each character with the mask token with probability $t$.
3. Run the bidirectional transformer on the corrupted sequence.
4. Apply cross-entropy only at the masked positions, averaged over all masked positions in the batch.

If the clean sequence is $x$, the binary mask is $m$, and the corrupted input is $\tilde{x}$, the loss is

$$
\mathcal{L} =
\frac{\sum_i m_i \, \mathrm{CE}\!\left(f_\theta(\tilde{x})_i,\, x_i\right)}
     {\sum_i m_i}.
$$

A detail worth noticing: in this particular model, $t$ is **not** passed to the transformer. There is no timestep embedding. The visible pattern of masks is the only signal telling the network how corrupted the block is. That keeps the model small and simple. Larger diffusion models often condition on $t$ explicitly so the same network can behave differently at different noise levels.

## Conditioning: what guides the cleanup?

It helps to separate two kinds of conditioning that are often lumped together.

**Conditioning on the corruption level.** This is what a timestep embedding provides: “clean up a little” versus “clean up a lot.” In tiny-diffusion, the mask pattern carries this information implicitly. In other diffusion systems, the timestep can be supplied through an embedding, adaptive normalization, or a schedule-aware architecture.

**Conditioning on content.** A diffusion language model can also be guided by visible text that must not change. During sampling, tiny-diffusion fixes a prompt at the start of the block and masks the continuation. The prompt characters are clamped at every pass, so the model is always denoising the rest of the block conditioned on that prefix. Nothing stops the same idea from fixing characters in the middle of a block as well: that is text infilling, and it is where bidirectional context becomes especially useful.

Other diffusion systems add richer conditions such as a class label, a separate text encoder, or classifier-free guidance. The tiny model here does not. Its condition is simply the set of characters that are currently visible in the same block. That is enough to make the mechanics concrete.

![A schematic denoising trace for the fixed prompt "to be or " and a nine-character masked continuation. At the start all nine positions are masked. Pass one commits four confident characters, pass two commits four more, and pass three commits the final character. Blue prompt tiles never change, amber dashed tiles are still masked, green tiles were filled on the current pass, and teal tiles were filled on earlier passes.](/images/diffusion/denoising-trace.svg)

_Figure 3. Confidence-threshold denoising with a clamped prompt. The characters in this schematic are illustrative, not model output._

Figure 3 shows the sampling loop. On each pass, the transformer predicts a distribution for every masked position at once. The sampler converts those predictions into top-$k$ candidate tokens and a confidence score, then commits the positions whose confidence passes a threshold. If no position passes, it commits at least the single most confident one. Committed characters stay fixed, and the remaining masks are predicted again.

The order is not fixed from left to right. A space or a common letter may be filled early while a more ambiguous word waits. The number of passes is also data-dependent: one pass might resolve several characters, while another resolves only one. The notebook's sampler fills a block of up to 240 new characters after a 16-character prompt, one block at a time.

## What changes inside the transformer?

Once the objective is clear, the architecture comparison is surprisingly small. Both models in this experiment are the same six-layer, 384-wide, six-head character transformer: RoPE positions, QK RMSNorm, a squared-ReLU MLP, untied input and output embeddings, and about 10.7 million parameters. The notebook shows the shared trunk and the two model definitions in editable cells.

![Both models share token embeddings, RoPE, six transformer blocks, and an output head. The autoregressive GPT uses causal lower-triangular attention and computes next-character loss at all six positions. Masked diffusion uses full bidirectional attention and computes loss only at the two masked positions; it samples by committing confident masked positions and repeating.](/images/diffusion/two-objectives.svg)

_Figure 4. The architecture is shared. Causality and where the loss is applied account for the difference between the two models._

There are only two implementation differences inside the network.

**1. The attention mask.** GPT uses causal attention: each position can attend only to itself and positions to its left, which is a lower-triangular mask. Masked diffusion uses full bidirectional attention, so a masked position can read visible characters on both sides. In the implementation, this is a single `is_causal` switch in scaled dot-product attention. Everything around it stays the same.

**2. The loss mask.** GPT predicts the next character at every position and applies cross-entropy everywhere, while blocking the reserved mask symbol from its softmax. Diffusion predicts a clean character at every position too, but applies cross-entropy only where the input was masked. With $t \sim U[0,1]$, roughly half the characters contribute to the loss on average, although the full block still passes through the transformer every step.

That difference in supervision changes the shape of the learning problem. GPT is trained on $p(x_i \mid x_{<i})$: the future is always hidden. Diffusion is trained on $p(x_i \mid x_{\text{visible}})$, where the visible set can include characters on both sides. Diffusion therefore learns to use right-hand context and to fill gaps, two things a causal model cannot do directly. The trade-off is that its training signal is sparse per block, and its losses are not comparable to GPT's next-token loss.

## What this means for performance and accuracy

The implementation differences above show up in several practical places.

|                         | Autoregressive GPT                       | Masked diffusion                                                      | What it means                                                                                         |
| ----------------------- | ---------------------------------------- | --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Attention               | Causal                                   | Bidirectional                                                         | Diffusion can use both sides; full attention does more work per layer.                                |
| Training target         | Next character at every position         | Clean character at masked positions only                              | Diffusion supervises fewer tokens per block on average but still processes the whole block.           |
| Training FLOPs per step | Baseline                                 | About 5% more in this setup                                           | More attention entries are active, though projections dominate the step.                              |
| Sampling                | One forward pass per generated character | Several passes over a block; many positions can be committed per pass | Diffusion can parallelize within a block, but pass count is variable and there is no causal KV cache. |
| Natural strength        | Fluent left-to-right continuation        | Filling gaps and revising with two-sided context                      | The best objective depends on the task, not just on architecture.                                     |

**Training cost is similar per step, but the supervision is not.** Both models process a 256-character block through the same transformer. Diffusion's fully bidirectional attention makes one step slightly more expensive in model FLOPs, about 5% here because attention is only part of the step. The more important difference is that diffusion receives gradients only on masked slots. Doubling diffusion steps would roughly match the number of loss-bearing characters, but it would also double the number of full transformer passes. That is why the notebook plots accuracy against cumulative FLOPs and training time, not only step count.

**Sampling has a different cost profile.** An autoregressive model generates one character per forward pass; production systems add a KV cache so each new character only computes attention over the cached past. Diffusion commits some characters and leaves the rest masked, so the number of passes depends on how confident the model is. A pass can produce many characters in parallel, or only one, and each pass still runs the whole block through a bidirectional model. Diffusion has no causal KV cache to exploit. In the notebook, the GPT sampler also omits a KV cache so the two implementations stay simple, which means these timings are not a serving benchmark.

**Bidirectional context helps different tasks.** For infilling, where both left and right context are visible, diffusion has a structural advantage: it is trained to condition on arbitrary visible positions. For open-ended continuation, the future is initially all masks, so the only way to use future context is to guess some tokens, commit them, and condition on those guesses. Confidence-based ordering helps by filling easy positions first, but early commitments can still steer later ones. GPT avoids this particular issue by never conditioning on its own future predictions in the same block.

**Accuracy needs a task that fits both models.** The shared metric in this experiment asks the same question of both arms: given 255 real characters and nothing to the right, predict the next character. GPT reads the prefix directly; diffusion reads the prefix followed by one mask token. This is a fair common probe, but it is deliberately prefix-only, so it does not test diffusion's ability to use right-hand context. The notebook therefore also reports diffusion's native masked-denoising accuracy on full blocks. It is a different diagnostic, not a head-to-head score, and it should not be mixed into one winner-take-all number.

## The small experiment

The notebook compares the two objectives on Tiny Shakespeare with a shared 66-symbol vocabulary, identical initialization for a given seed, and disjoint train, validation, and test regions. Both arms use the six-layer, 384-wide model and train for 2,000 steps each on the same GPU. The full run follows a 60-step smoke check with a smaller model. Every seed is run for both arms, with their order alternated to reduce drift from GPU conditions.

The notebook's model cells are editable: the shared `Transformer` is defined once, and the `GPT` and `Diffusion` cells only supply their attention setting and loss. Editing those cells changes the model used by the smoke and full runs, and each edited version gets its own result directory.

For each run, the harness records validation and test next-character accuracy, average step time, processed characters per second, model FLOPs, MFU, and peak memory. Model FLOPs include the transformer and output head, forward plus backward, with active attention entries counted explicitly. MFU divides model FLOPs by step time and the GPU's peak throughput; on a T4 the FP16 peak used here is 65 TFLOPS. Evaluation, checkpointing, and sampling are outside the training-step timer.

## Results

Pending the T4 runs. The notebook prints the final validation and test accuracy, MFU, step time, peak memory, the accuracy-versus-compute and accuracy-versus-time curves, sample generations, and a denoising trace. The tables and plots will go here once the 2,000-step runs finish.

## Limits

This is one small character-level dataset and one 10.7-million-parameter model. The common next-character accuracy is prefix-only, so it misses part of what bidirectional diffusion can do. The diffusion sampler uses a simple confidence threshold rather than a tuned schedule, and the autoregressive sampler omits a KV cache. The experiment isolates training objectives at a scale that fits in a notebook; it is not a verdict on diffusion versus autoregressive language models at large scale.

## Credits

Backbone, tokenizer, Tiny Shakespeare setup, and sampling algorithms are adapted from [nathanrs/tiny-diffusion](https://github.com/nathanrs/tiny-diffusion).
