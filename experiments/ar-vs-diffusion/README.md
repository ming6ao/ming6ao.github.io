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
| `transformer.py` | Shared transformer backbone, configuration, and model factories |
| `model.py` | Default `GPT` and `Diffusion` arms and `sample_diffusion_mask` |
| `lab.py` | Notebook helpers: save model cells, assemble/verify, trainers, results, samples |
| `model_loader.py` | Optional override that installs an edited model module for a worker |
| `data.py` | Tiny Shakespeare download, checksum, tokenizer, splits, fixed windows |
| `evaluate.py` | Common next-character accuracy and diffusion denoising accuracy |
| `flops.py` | Analytic model FLOPs and MFU |
| `train.py` | One arm: `Trainer` loop, evaluation, step-only timing, checkpoints, CLI |
| `launch.py` | Sequential single-GPU runner; alternates arm order across seeds |
| `sampling.py` | Qualitative AR and confidence-based block diffusion samplers |
| `test_harness.py` | Small correctness checks |

## Colab notebook

Open `notebooks/ar-vs-diffusion-colab.ipynb` in Colab with a GPU runtime. It
installs the `colab-setup` package from this repository, sparse-clones the
experiment files, downloads the Tiny Shakespeare release asset (SHA-256
checked), and prints result tables and plots.

The committed notebook stores no cell outputs, so its Colab page shows no plots
until the run cell completes in a live runtime. `lab.show_results()` plots saved
evaluation points even for partial runs, saves `accuracy_curves.png` in the
model-hash output directory, and prints that path for downloading into the post.
Plot markers are included so a single evaluation point (for example the 60-step
quick check) is still visible.

The shared notebook setup helpers live under `src/setup/` in the `colab-setup`
package. The first code cell imports `open_notebook_lab` from `setup` after
installing the package; local development can instead run `pip install -e .`
once and skip the install line.

The notebook's model-definitions cell defines the `GPT` and `Diffusion` losses
and `sample_diffusion_mask`, which chooses the boolean mask positions replaced
by the mask token during diffusion training. The shared backbone lives in
`transformer.py`; its `Transformer` contract documents the `causal` flag and
`compute_loss(self, logits, targets, mask=None)` return values. The contract
and the `sample_diffusion_mask` call flow are also documented inline in typed
docstrings and comments in the editable code cell. A diffusion subclass
receives the mask produced by
`sample_diffusion_mask(batch_size, block_size, generator, device)`, a boolean
`(batch_size, block_size)` tensor, and must average cross-entropy over `True`
positions; AR receives `mask=None` and applies next-character cross-entropy
everywhere.

`lab.py` handles saving the model cell, assembling and verifying
`notebook_model.py`, creating trainers for the visible notebook loop, plotting
results, and loading samples. The assembled model is installed as the active
`model` module, so edits to losses or masking change the training run. Each
assembled model hash gets its own `model-<hash>/` output directory, so editing
the model does not reuse old runs. The standalone CLI uses `launch.py
--model-file` to pass the same file to workers.

The notebook has two run sections that execute in order. The 60-step quick-check
cell trains both arms and immediately shows its results and samples. The
2,000-step full-run cell then resumes from those checkpoints and finishes the
remaining steps, followed by the final results and samples cell.

The training loop is visible directly in the notebook:

```python
for seed in lab.seeds:
    for arch in lab.arm_order(seed):
        trainer = lab.trainer(arch, seed, steps=..., device="cuda")
        start_step = trainer.restore()
        for step in range(start_step + 1, target_steps + 1):
            trainer.train_step(step)
            if step % trainer.eval_every == 0 or step == target_steps:
                trainer.evaluate_and_checkpoint(step)
        trainer.finish()
```

`restore()` loads `<model-dir>/<arch>/seed<seed>/last.pt` when present and
returns its saved step; otherwise it returns 0. `evaluate_and_checkpoint()`
writes evaluation metrics and overwrites `last.pt` at each evaluation and at
the final step. The full run therefore starts at step 61 after the quick run.
Delete the `model-<hash>/` output directory to start from scratch.

## Local checks

Python 3.10+ and PyTorch 2.4+ are required. Matplotlib is only needed for the
notebook plots and is preinstalled in Colab.

```bash
cd experiments/ar-vs-diffusion

# Correctness checks
python test_harness.py

# Short CPU check
python launch.py --gpu -1 --steps 2 --seeds 0 --out results_check

# Full 2,000-step run on one GPU (same step cap for both arms)
python launch.py --gpu 0 --steps 2000 --seeds 0,1,2 --out results_2k
```

`launch.py` passes unrecognized flags through to `train.py`, for example
`--precision fp32`, `--lr 3e-4`, `--peak-tflops 65`, or `--resume`. To run with
an alternate model module, pass `--model-file path/to/model.py` to `launch.py`.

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
- **Equal step budget:** the notebook trains both arms for 2,000 steps. At the
  same step count, the diffusion step costs about 5% more model FLOPs because
  its attention is bidirectional, so the notebook plots accuracy against both
  cumulative FLOPs and step time.
