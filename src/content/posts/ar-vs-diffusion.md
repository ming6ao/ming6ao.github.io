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
description: "A draft experiment comparing autoregressive and masked diffusion language models trained from scratch on the same synthetic addition task with the same transformer."
---

> [!NOTE]
> This post is a draft. The experiment code and driver notebook are ready, but the full T4 run and its results are still pending. Numbers and analysis will be added once the run finishes.

Autoregressive and diffusion language models are often compared as if they were different architectures. In this experiment they are not. Both models use the same transformer, the same parameter count, the same initialization, and the same optimizer. Only two things change: the attention mask and the training objective.

The testbed is a synthetic addition task. Every model trains from scratch on two-digit sums and is evaluated by exact-match accuracy on held-out examples. That keeps the experiment small enough to run on two T4 GPUs and makes the difference between the two objectives easy to isolate.

> [!DEFINITION] Autoregressive and diffusion language models
> An autoregressive (AR) language model predicts each token from the tokens before it, using causal attention. A masked diffusion language model starts from masked answer tokens and learns to recover them, using bidirectional attention over the prompt and the partially masked answer.

## One transformer, two masks

The shared model is a decoder-only transformer with RMSNorm, a GELU MLP, learned positional embeddings, and tied input and output embeddings. The only architectural switch is `causal`:

- **Autoregressive:** causal attention. Position $i$ sees only positions $0$ through $i$.
- **Masked diffusion:** bidirectional attention. Every position sees the prompt and the current answer state.

Both models have the same number of trainable parameters to the last parameter. For the `full` preset that is 29,548,800 parameters.

The implementation lives in `experiments/ar-vs-diffusion/`:

| File                  | Purpose                                                    |
| --------------------- | ---------------------------------------------------------- |
| `tasks.py`            | Token layout and the addition task generator               |
| `model.py`            | Shared transformer; `causal` selects the model family      |
| `objectives.py`       | Autoregressive cross-entropy and the masked diffusion loss |
| `samplers.py`         | Greedy decoders for both models                            |
| `train.py`            | One worker: trains one model and writes metrics            |
| `launch.py`           | Starts one worker per GPU and prints a summary table       |
| `kaggle_driver.ipynb` | Runs one pair of models on a Kaggle T4 x2 session          |

## Autoregressive objective

The autoregressive model sees the prompt $x$ and earlier answer tokens $y_{<t}$, and predicts the next answer token $y_t$. The loss is the mean cross-entropy over the answer positions only:

$$
\mathcal{L}_{\mathrm{AR}}
= -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})
$$

The prompt is never a target. During training, the full sequence is shifted by one token so that each position predicts the next token, and the logits over the prompt region are discarded.

## Masked diffusion objective

The diffusion model keeps the prompt visible and corrupts the answer. For each example, a mask rate $t$ is sampled uniformly from $[t_{\min}, 1]$. Each answer token is then independently replaced by the mask token with probability $t$. The model sees the prompt plus the noisy answer $\tilde{y}$ and predicts the original token at every masked position.

The implementation follows the absorbing (masked) diffusion formulation from [Sahoo et al., 2024](https://arxiv.org/abs/2406.07524). With the `inv_t` weighting, each sequence contributes its masked cross-entropy divided by its mask rate:

$$
\mathcal{L}_{\mathrm{MDM}}
= \mathbb{E}_{t \sim U[t_{\min}, 1]}
\left[
\frac{1}{t} \,
\mathbb{E}_{\tilde{y} \mid y, t}
\left[
\frac{1}{|\{i : m_i = 1\}|}
\sum_{i : m_i = 1}
-\log p_\theta(y_i \mid x, \tilde{y})
\right]
\right]
$$

Here $m_i = 1$ means answer position $i$ was masked. The code computes the mean over masked positions per sequence and then averages over the batch. The mask token is blocked from the output distribution, so a model can never predict it.

> [!DEFINITION] Mask rate and absorbing diffusion
> The mask rate $t$ is the probability that an answer token is replaced by the mask token. In absorbing diffusion, the mask state is absorbing: once a token is masked, the forward process keeps it masked until denoising reveals it. The reverse process predicts the clean token from the current noisy sequence.

## Decoding

Both models use greedy decoding during evaluation.

- **Autoregressive:** one forward pass per answer token, left to right. For a two-digit addition the answer has three tokens, so decoding takes three passes.
- **Diffusion:** start from a fully masked answer and denoise it in a fixed number of steps. At each step the model predicts all masked positions, then reveals the most confident positions and keeps the rest masked. Each step reveals an equal share of the remaining positions, and the final step reveals everything left. One pass per denoising step.

The diffusion evaluation reports accuracy at several step counts (`acc@1`, `acc@2`, and `acc@3` for two-digit answers), alongside the autoregressive `acc@seq`. This separates the quality of the learned distribution from the cost of the sampler.

## Task and training setup

Each example is a zero-padded addition problem. The prompt is `a+b=` and the answer is the three-digit zero-padded sum. The vocabulary has 13 tokens: the digits `0` through `9`, `+`, `=`, and the mask token `#`.

The train and test splits use a fixed split seed independent of the model seed, so every run sees the same data. The two presets are:

| Preset  | Layers | Width | Heads | Parameters | Steps | Batch | Train / eval |
| ------- | -----: | ----: | ----: | ---------: | ----: | ----: | -----------: |
| `smoke` |      2 |    64 |     2 |    103,552 | 1,500 |   128 |  4,000 / 500 |
| `full`  |      6 |   640 |    10 | 29,548,800 | 4,000 |   256 |  9,000 / 500 |

Both models use AdamW with a cosine learning-rate schedule and a short warmup. The `full` preset uses a peak learning rate of $5 \times 10^{-4}$, 100 warmup steps, and evaluation every 250 steps. The `smoke` preset is a CPU check that runs both models in under a minute.

Each run writes a `manifest.json`, a JSONL metrics file, a checkpoint, and a final `done.json`. The metrics include step, wall-clock training time, training loss, tokens per second, training token count, an estimated training floating-point count (`6 * parameters * tokens`), peak GPU memory, and exact-match accuracy.

## Running the experiment

The [Kaggle driver notebook](https://github.com/ming6ao/ming6ao.github.io/blob/main/experiments/ar-vs-diffusion/kaggle_driver.ipynb) runs one seed of the pair on a T4 x2 session. Upload `experiments/ar-vs-diffusion/` as a Kaggle dataset, attach it to a notebook with the GPU T4 x2 accelerator, and run all cells. The driver installs nothing and reads its settings from `DRIVER_*` environment variables:

- `DRIVER_PRESET=full` for the real run, or `smoke` for a small check.
- `DRIVER_SEEDS=0` by default; pass a comma-separated list to run several seeds.
- `DRIVER_GPUS=0,1` gives the autoregressive model one T4 and the diffusion model the other.

`launch.py` starts both workers at the same time, each with its own `CUDA_VISIBLE_DEVICES` value. The driver then copies the small result files into `output/` and writes a merged `results.csv`.

For a local CPU check:

```bash
python launch.py --gpus -1 --preset smoke --out results_local
```

## Results status

This draft does not yet include the full T4 measurements. The pending results section should report, for each seed and both models:

- Exact-match accuracy on the held-out test split, including diffusion accuracy across denoising step counts.
- Wall-clock training time, tokens per second, and peak GPU memory.
- Parameter count and estimated training FLOPs, to confirm the comparison is matched.
- The accuracy and loss curves over training, so convergence speed is visible and not just the final point.

## Limits

- **Synthetic task.** Two-digit addition tests algorithmic learning in a small vocabulary. It is not a proxy for open-ended language modeling.
- **Small models.** Both models are trained from scratch at about 30 million parameters. The relative cost of attention and the number of denoising steps will differ at larger scale.
- **Greedy decoding only.** The experiment compares greedy AR decoding with greedy diffusion denoising. It does not measure sampling quality or diversity.
- **Forward-pass accounting.** One AR pass emits one token, while one diffusion pass predicts every masked position. Wall-clock time and forward-pass count answer different questions, so both belong in the results table.
