# Autoregressive versus diffusion language models

This folder holds the experiment for the comparison post.
Both models train from scratch on one synthetic addition task.
The architecture is the same. Only the attention mask and the objective change.

## Files

| File | Purpose |
| --- | --- |
| `tasks.py` | Token layout and the addition task generator |
| `model.py` | Shared transformer; `causal` selects the model family |
| `objectives.py` | Autoregressive cross-entropy and the masked diffusion loss |
| `samplers.py` | Greedy decoders for both models |
| `train.py` | One worker: trains one model and writes metrics |
| `launch.py` | Starts one worker per GPU and prints a summary table |

## Runs and outputs

Each run writes to `results/<arch>/seed<seed>/`:

- `metrics.jsonl`: one line per evaluation.
- `manifest.json`: settings, device name, parameter count, library versions.
- `last.pt`: model and optimizer state.
- `done.json`: final summary, written at the end.

The metrics record the step, elapsed time, training loss, tokens per second,
training token count, an estimated training floating point count
(`6 * parameters * tokens`), peak memory, and exact-match accuracy.

## Local smoke test

The smoke preset uses a two-layer, 64-wide model and 1500 steps.
On a CPU it finishes both models in about 20 seconds.

```bash
python launch.py --gpus -1 --preset smoke --out results_local
```

Use `--eval-digits 3` to test generalization from two-digit to three-digit sums.
Use `--diff-steps 1,2,3` to set the diffusion step counts for evaluation.
Use `--weighting uniform` to switch the diffusion loss weight.
Use `--resume` to continue from `last.pt`.
Use `--skip-done` to skip runs that already have `done.json`.

## Kaggle run

1. Upload this folder as a Kaggle dataset.
2. Create a notebook with the "GPU T4 x2" accelerator.
3. Mount the dataset. The path is `/kaggle/input/<dataset-name>/ar-vs-diffusion`.
4. Run one seed.

```python
!python /kaggle/input/<dataset-name>/ar-vs-diffusion/launch.py \
    --gpus 0,1 --seeds 0 --preset full --out /kaggle/working/results
```

`launch.py` sets `CUDA_VISIBLE_DEVICES` for each worker.
The autoregressive model gets GPU 0 and the diffusion model gets GPU 1.
Both run at the same time.

After the run, copy `/kaggle/working/results` into the notebook output.
The files are small: comma separated metrics, a manifest, and two checkpoints.

## Default shapes

| Preset | Layers | Width | Heads | Parameters | Steps |
| --- | --- | --- | --- | --- | --- |
| `smoke` | 2 | 64 | 2 | 103,552 | 1500 |
| `full` | 6 | 640 | 10 | 29,548,800 | 4000 |

Both models in a pair have the same parameter count to the last parameter.
