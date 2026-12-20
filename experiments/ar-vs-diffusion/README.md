# Autoregressive vs. diffusion, built on tiny-diffusion

This experiment compares the two character-level language models from
[nathanrs/tiny-diffusion](https://github.com/nathanrs/tiny-diffusion) on Tiny
Shakespeare. The backbone, tokenizer, optimizer, and sampling algorithms are
adapted from tiny-diffusion v2.0.0 (MIT license, pinned at commit
`667853bc829192637ef932692f32aa82b6f09b5a`). The upstream source is vendored
unchanged under `upstream/tiny-diffusion/`.

The companion notebook is
[`notebooks/ar-vs-diffusion-colab.ipynb`](../../notebooks/ar-vs-diffusion-colab.ipynb).

## What the harness adds

- One shared 66-symbol vocabulary for both arms. The extra `_` row is the mask
  token; AR blocks it from its softmax. Both models have the same number of
  parameters and the same initialization for a given seed.
- A disjoint 90/5/5 train/validation/test split of Tiny Shakespeare.
- A common next-character accuracy on fixed windows: given the same 255 real
  characters, predict the next character. AR reads the prefix; diffusion reads
  the prefix plus one mask at the final position. Diffusion's native masked
  denoising accuracy is reported separately at the end.
- Step-only training timing, model-FLOP accounting, and MFU. Evaluation,
  checkpointing, and sample generation are excluded from the step timer.

The diffusion objective is tiny-diffusion's own objective: a per-sequence mask
rate sampled uniformly from `[0, 1]`, Bernoulli masking of each block token,
and mean cross-entropy over masked tokens. It is not the `1/t`-weighted MDLM
bound, and its validation loss is not comparable to AR's next-token loss.

## Files

| File | Purpose |
| --- | --- |
| `model.py` | Shared tiny-diffusion backbone; `causal` selects AR or diffusion |
| `data.py` | Tiny Shakespeare download, checksum, tokenizer, splits, fixed windows |
| `evaluate.py` | Common next-character accuracy and diffusion denoising accuracy |
| `flops.py` | Analytic model FLOPs and MFU |
| `train.py` | One arm: training, evaluation, step-only timing, checkpoints |
| `launch.py` | Sequential single-GPU runner; alternates arm order across seeds |
| `sampling.py` | Qualitative AR and confidence-based block diffusion samplers |
| `test_harness.py` | Small correctness checks |

## Colab notebook

Open `notebooks/ar-vs-diffusion-colab.ipynb` in Colab with a GPU runtime. It
clones this repository through `notebooks/_colab_setup.py`, downloads the
Tiny Shakespeare release asset (SHA-256 checked), runs a full configuration by
default, and prints the result tables and plots. The notebook's default
`MODE="matched"` trains both arms for 10,000 steps; `MODE="upstream"` uses
5,000 AR steps and 10,000 diffusion steps.

## Local checks

Python 3.10+ and PyTorch 2.4+ are required. Matplotlib is only needed for the
notebook plots and is preinstalled in Colab.

```bash
cd experiments/ar-vs-diffusion

# Correctness checks
python test_harness.py

# Fast CPU check (about 10 seconds)
python launch.py --gpu -1 --preset smoke --seeds 0 --out results_smoke

# Full upstream recipe on one GPU
python launch.py --gpu 0 --preset full --ar-steps 5000 --diff-steps 10000 --out results_upstream

# Full compute-matched run (same step cap for both; 10,000 is the upstream diffusion budget)
python launch.py --gpu 0 --preset full --steps 10000 --seeds 0,1,2 --out results_matched
```

`launch.py` passes unrecognized flags through to `train.py`, for example
`--precision fp32`, `--lr 3e-4`, `--peak-tflops 65`, or `--resume`.

## Metrics

For each evaluation, `metrics.jsonl` records the step, training loss since the
last evaluation, clean step time, processed and loss-bearing characters per
second, cumulative model FLOPs, MFU, peak memory, validation accuracy, and (at
the final step) test accuracy.

- **Model FLOPs per step:** linear projections, attention QK and AV, and the
  LM head, forward plus backward. Causal attention counts active triangular
  entries; diffusion attention counts all entries. Backward is `2 x forward`.
- **MFU:** `model FLOPs / (training-step seconds * peak FLOP/s)`. Peaks for T4,
  L4, A100, and V100 are looked up for the resolved precision; override with
  `--peak-tflops` on other devices.
- **Upstream 5k/10k budget:** doubling diffusion steps roughly matches the
  number of loss-bearing tokens, not compute. At the same step count, the
  diffusion step costs about 5% more model FLOPs because its attention is
  bidirectional; the matched comparison plots accuracy against cumulative FLOPs
  and step time.
