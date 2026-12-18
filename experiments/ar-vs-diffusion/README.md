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

## Kaggle driver notebook

`kaggle_driver.ipynb` runs one seed of the pair and copies the small result
files into `/kaggle/working/output`. It installs nothing.

1. Upload this folder as a Kaggle dataset and attach the dataset.
2. Set the accelerator to "GPU T4 x2" and open the notebook.
3. Run all cells. The default settings use the `full` preset and GPUs `0,1`.

Cell 2 reads its settings from environment variables.

| Variable | Default | Use |
| --- | --- | --- |
| `DRIVER_PRESET` | `full` | `smoke` for a small run |
| `DRIVER_GPUS` | `0,1` | `-1` for the CPU |
| `DRIVER_SEEDS` | `0` | comma separated seeds |
| `DRIVER_DIGITS` | `2` | operand digit count |
| `DRIVER_SKIP_DONE` | `1` | skip runs that have `done.json` |
| `DRIVER_KEEP_CHECKPOINTS` | `0` | `1` keeps `last.pt` for `--resume` |
| `DRIVER_CODE` | none | path to this folder for a local run |
| `DRIVER_WORK` | `/kaggle/working` | output root; use a temporary path locally |

The last cell copies four files per run into `output/<arch>/seed<seed>/`:
`metrics.jsonl`, `manifest.json`, `done.json`, and `worker.log`.
It also writes `output/results.csv` with one row per evaluation, and
`output/run_notes.txt` with the command line, the device names, and the times.
It removes `last.pt` unless `DRIVER_KEEP_CHECKPOINTS` is `1`.

## Default shapes

| Preset | Layers | Width | Heads | Parameters | Steps |
| --- | --- | --- | --- | --- | --- |
| `smoke` | 2 | 64 | 2 | 103,552 | 1500 |
| `full` | 6 | 640 | 10 | 29,548,800 | 4000 |

Both models in a pair have the same parameter count to the last parameter.
