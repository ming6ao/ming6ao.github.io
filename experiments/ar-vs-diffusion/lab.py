"""Notebook helpers for editable AR/diffusion model cells and experiment runs.

The notebook defines the arm-specific ``compute_loss`` methods and diffusion
mask function. This module saves those cells, assembles and verifies them into
an importable override model, launches training, and reports results.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from IPython import get_ipython

from model_loader import MODEL_FILE_ENV

ARCHS = ("ar", "diffusion")
COLORS = {"ar": "#2563eb", "diffusion": "#dc2626"}
CELL_MARKER = "# === end of editable model cell ==="

_MODEL_HEADER = """# Generated from editable notebook cells.
from __future__ import annotations

import torch
from transformer import (
    ModelConfig,
    Transformer,
    block_mask_token,
    build_model_from_classes,
    count_parameters,
)
"""

_MODEL_FOOTER = """

_ARMS = {"ar": GPT, "diffusion": Diffusion}


def build_model(cfg, arch, seed=None):
    return build_model_from_classes(cfg, arch, _ARMS, seed)
"""


class NotebookLab:
    """High-level helper used by ``ar-vs-diffusion-colab.ipynb``."""

    def __init__(
        self,
        exp_dir,
        *,
        seeds=(0,),
        steps=2000,
        precision="auto",
        peak_tflops=None,
        log_every=20,
        results_root=None,
    ):
        self.exp_dir = Path(exp_dir).resolve()
        self.seeds = list(seeds)
        self.steps = int(steps)
        self.precision = precision
        self.peak_tflops = peak_tflops
        self.log_every = log_every
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        if results_root is not None:
            self.results_root = Path(results_root)
        elif Path("/content").exists():
            self.results_root = Path("/content/ar-vs-diffusion-results")
        else:
            self.results_root = self.exp_dir / "results_colab"

        self.parts_dir = self.results_root / ".model_parts"
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.model_file = None
        self.out = None

        device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )
        print(
            f"device: {device_name} | seeds: {self.seeds} | "
            f"steps: {self.steps} | output root: {self.results_root}"
        )

    def save_model_cell(self, name):
        """Save the current notebook cell, minus the marker and this call."""
        source = get_ipython().user_ns["In"][-1]
        if CELL_MARKER not in source:
            raise ValueError(f"model cell must contain {CELL_MARKER!r}")
        code = source.split(CELL_MARKER, 1)[0].rstrip() + "\n"
        path = self.parts_dir / f"{name}.py"
        path.write_text(code)
        print(f"saved {name} ({len(code.splitlines())} lines)")

    def _model_source(self, parts):
        fragments = []
        for name in parts:
            path = self.parts_dir / f"{name}.py"
            if not path.exists():
                raise RuntimeError(
                    f"Missing saved model part {name!r}. Run the editable model cell first."
                )
            fragments.append(path.read_text().rstrip())
        return _MODEL_HEADER + "\n" + "\n\n\n".join(fragments) + _MODEL_FOOTER

    def assemble_model(self, parts=("model",)):
        """Write, load, and verify ``notebook_model.py`` from saved model cells."""
        self.model = None
        self.model_file = self.results_root / "notebook_model.py"
        self.model_file.write_text(self._model_source(parts))
        os.environ[MODEL_FILE_ENV] = str(self.model_file)

        digest = hashlib.sha256(self.model_file.read_bytes()).hexdigest()[:8]
        self.out = self.results_root / f"model-{digest}"
        self.out.mkdir(parents=True, exist_ok=True)

        spec = importlib.util.spec_from_file_location("notebook_model", self.model_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot import {self.model_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["notebook_model"] = module
        spec.loader.exec_module(module)
        self.model = module
        sys.modules["model"] = module
        if "sampling" in sys.modules:
            importlib.reload(sys.modules["sampling"])

        print(f"model: {digest} | output: {self.out}")
        self._verify_model(module)
        return module

    def _require_model(self):
        if self.model is None:
            raise RuntimeError("Run lab.assemble_model() after editing model cells.")
        return self.model

    def _verify_model(self, module):
        """Check split integrity, shared initialization, parameters, and mask hook."""
        import data
        import flops
        import train

        d = data.load_data(data.ensure_data())
        cfg = module.ModelConfig(vocab_size=d.vocab_size, **train.CONFIG["model"])
        ar = module.build_model(cfg, "ar", seed=0)
        diff = module.build_model(cfg, "diffusion", seed=0)

        pairs = zip(ar.state_dict().items(), diff.state_dict().items())
        assert module.count_parameters(ar) == module.count_parameters(diff)
        assert all(
            torch.equal(a, b)
            for (name, a), (_, b) in pairs
            if not name.startswith(("cos", "sin"))
        )
        assert d.train.numel() + d.val.numel() + d.test.numel() == d.total_chars
        assert int((d.train == d.mask_token_id).sum()) == 0

        mask_fn = getattr(module, "sample_diffusion_mask", None)
        if not callable(mask_fn):
            raise RuntimeError(
                "editable model cell must define sample_diffusion_mask"
            )
        mask_gen = torch.Generator(device="cpu").manual_seed(0)
        mask = mask_fn(8, 32, mask_gen, torch.device("cpu"))
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != (8, 32)
            or mask.dtype != torch.bool
        ):
            raise RuntimeError(
                "sample_diffusion_mask must return a boolean tensor of shape "
                "(batch_size, block_size)"
            )

        print("vocab:", d.vocab_size, "| params:", f"{module.count_parameters(ar):,}")
        for arch in ARCHS:
            f = flops.train_flops_per_step(cfg, train.CONFIG["batch_size"], arch)
            print(f"FLOPs per step ({arch}): {f / 1e12:.3f} x 10^12")
        print(f"sample mask density: {100 * mask.float().mean().item():.1f}%")

    def _launch(self, steps, seeds, out, skip_done, resume=False):
        self._require_model()
        cmd = [
            sys.executable,
            str(self.exp_dir / "launch.py"),
            "--model-file", str(self.model_file),
            "--gpu", str(0 if self.device.index is None else self.device.index)
            if self.device.type == "cuda" else "-1",
            "--seeds", ",".join(str(seed) for seed in seeds),
            "--out", str(out),
            "--precision", self.precision,
            "--log-every", str(self.log_every),
        ]
        if steps is not None:
            cmd += ["--steps", str(steps)]
        if self.peak_tflops is not None:
            cmd += ["--peak-tflops", str(self.peak_tflops)]
        if skip_done:
            cmd.append("--skip-done")
        if resume:
            cmd.append("--resume")

        # Pipe child output through Python so it renders in Jupyter/Colab cell
        # output (a child inheriting stdout would bypass IPython's OutStream).
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        print("$", " ".join(str(part) for part in cmd), flush=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            print(line, end="", flush=True)
        code = proc.wait()
        if code != 0:
            raise subprocess.CalledProcessError(code, cmd)

    def arm_order(self, seed):
        """Return the arm order used for a seed (same alternation as launch.py)."""
        return list(ARCHS) if seed % 2 == 0 else list(reversed(ARCHS))

    def _resolve_device(self, device):
        device = torch.device(device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "No CUDA GPU detected. In Colab choose Runtime > Change runtime type > "
                    "T4 GPU, then Runtime > Restart session and Run all cells. "
                    f"(torch {torch.__version__}, CUDA {torch.version.cuda})"
                )
            index = 0 if device.index is None else device.index
            device = torch.device(f"cuda:{index}")
        elif device.type != "cpu":
            raise ValueError(f"unsupported device: {device}")
        self.device = device
        return device

    def trainer(self, arch, seed, steps=None, device="cuda"):
        """Create one arm/seed Trainer; call restore() to resume its checkpoint."""
        self._require_model()
        import train

        device = self._resolve_device(device)
        return train.Trainer(
            arch,
            seed,
            steps=self.steps if steps is None else int(steps),
            out=self.out,
            device=device,
            precision=self.precision,
            peak_tflops=self.peak_tflops,
            log_every=self.log_every,
        )

    def run(self, steps=None, device=torch.device("cpu"), resume=True):
        """Train both arms on ``device``; ``steps`` defaults to ``self.steps``.

        With ``resume=True`` (the default), workers continue from the latest
        saved ``last.pt`` checkpoint instead of restarting from step 0.
        """
        self._resolve_device(device)
        self._launch(
            self.steps if steps is None else int(steps),
            self.seeds,
            self.out,
            skip_done=True,
            resume=resume,
        )

    def _read_json(self, path):
        return json.loads(path.read_text()) if path.exists() else None

    def _read_metrics(self, arch, seed):
        path = self.out / arch / f"seed{seed}" / "metrics.jsonl"
        if not path.exists():
            return []
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        return [row for row in rows if row.get("val_acc") is not None]

    def show_results(self):
        """Print completed-run summaries and plot validation accuracy curves.

        Partial runs with saved evaluation rows are plotted too, so a shortened
        or interrupted run still produces a figure. The plot is saved to
        ``self.out / "accuracy_curves.png"`` and displayed inline.
        """
        self._require_model()
        import matplotlib.pyplot as plt

        runs = {}
        for arch in ARCHS:
            for seed in self.seeds:
                done = self._read_json(self.out / arch / f"seed{seed}" / "done.json")
                if done is not None:
                    runs[arch, seed] = done

        metrics = {
            arch: [
                rows
                for rows in (self._read_metrics(arch, seed) for seed in self.seeds)
                if rows
            ]
            for arch in ARCHS
        }
        if not runs and not any(metrics[arch] for arch in ARCHS):
            print("No finished runs or saved evaluation points in", self.out)
            print(
                "done.json is written after the final training step, and "
                "metrics.jsonl at each evaluation. Re-run the training loop to "
                "resume or complete training, then rerun this cell."
            )
            return

        if runs:
            print(
                f"{'arm':<10}{'seed':>5}{'steps':>7}{'val':>8}{'test':>8}"
                f"{'ms':>8}{'tok/s':>8}{'MFU':>7}"
            )
            for (arch, seed), row in runs.items():
                mfu = "-" if row.get("mfu") is None else f"{100 * row['mfu']:.1f}%"
                print(
                    f"{arch:<10}{seed:>5}{row['step']:>7}{row['val_acc']:>8.4f}"
                    f"{row['test_acc']:>8.4f}{row['step_ms']:>8.2f}"
                    f"{row['processed_tokens_per_s']:>8.0f}{mfu:>7}"
                )

            for arch in ARCHS:
                rows = [row for (a, _), row in runs.items() if a == arch]
                if not rows:
                    continue
                mfus = [row["mfu"] for row in rows if row.get("mfu") is not None]
                mfu = f"{100 * statistics.mean(mfus):.1f}%" if mfus else "-"
                test = statistics.mean(row["test_acc"] for row in rows)
                print(f"mean {arch}: test={test:.4f} MFU={mfu}")

            for (arch, seed), row in runs.items():
                if arch == "diffusion" and row.get("denoise_acc"):
                    acc = {k: round(v, 4) for k, v in row["denoise_acc"].items()}
                    print(f"denoise seed {seed}: {acc}")
        else:
            print("No finished runs yet; plotting partial validation curves.")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        for arch in ARCHS:
            series = metrics[arch]
            for rows in series:
                y = [100 * row["val_acc"] for row in rows]
                axes[0].plot(
                    [row["cumulative_flops"] / 1e15 for row in rows],
                    y,
                    color=COLORS[arch],
                    alpha=0.25,
                    marker="o",
                    markersize=3,
                )
                axes[1].plot(
                    [row["train_s"] / 60 for row in rows],
                    y,
                    color=COLORS[arch],
                    alpha=0.25,
                    marker="o",
                    markersize=3,
                )
            by_step = [{row["step"]: row for row in rows} for rows in series]
            if not by_step:
                continue
            for step in sorted(set.intersection(*(set(m) for m in by_step))):
                picked = [m[step] for m in by_step]
                y = 100 * statistics.mean(row["val_acc"] for row in picked)
                x = statistics.mean(row["cumulative_flops"] for row in picked) / 1e15
                t = statistics.mean(row["train_s"] for row in picked) / 60
                axes[0].plot(
                    x,
                    y,
                    color=COLORS[arch],
                    lw=2.4,
                    marker="o",
                    markersize=5,
                    label=arch,
                )
                axes[1].plot(
                    t,
                    y,
                    color=COLORS[arch],
                    lw=2.4,
                    marker="o",
                    markersize=5,
                    label=arch,
                )

        for ax, xlabel, title in (
            (axes[0], "Cumulative model FLOPs (10^15)", "Accuracy vs. training compute"),
            (axes[1], "Training-step time (minutes)", "Accuracy vs. training-step time"),
        ):
            ax.set(
                xlabel=xlabel,
                ylabel="Validation next-character accuracy (%)",
                title=title,
            )
            ax.grid(alpha=0.25)
            if ax.get_legend_handles_labels()[0]:
                ax.legend()
        path = self.out / "accuracy_curves.png"
        fig.savefig(path, dpi=160)
        print("saved", path)
        plt.show()

    def show_samples(self):
        """Print sample generations and a diffusion denoising trace."""
        module = self._require_model()
        import data
        import sampling

        seed = self.seeds[0]
        d = data.load_data(data.ensure_data())
        prompt = d.val[:16].tolist()
        samples = {}

        for arch in ARCHS:
            run_dir = self.out / arch / f"seed{seed}"
            manifest = self._read_json(run_dir / "manifest.json")
            if manifest is None or not (run_dir / "last.pt").exists():
                print("missing checkpoint:", arch, "seed", seed)
                continue

            m = module.build_model(
                module.ModelConfig(**manifest["model"]), arch
            ).to(self.device)
            state = torch.load(
                run_dir / "last.pt", map_location=self.device, weights_only=False
            )
            m.load_state_dict(state["model"])
            m.eval()

            if arch == "ar":
                out = sampling.sample_ar(
                    m, d, max_new_tokens=240, prompt=prompt, temp=0.8, seed=seed
                )
                frames = []
            else:
                out = sampling.sample_diffusion(
                    m,
                    d,
                    max_new_tokens=240,
                    prompt=prompt,
                    temp=0.8,
                    confidence_threshold=0.95,
                    top_k=2,
                    seed=seed,
                    collect_frames=True,
                )
                frames = out["frames"]
                print(
                    f"diffusion: {out['steps']} steps, "
                    f"{out['tokens_per_step']:.2f} chars/step"
                )

            text = out["generated"].replace("\n", " ")
            print(f"\n{arch.upper()}:\n{text}")
            samples[arch] = {k: out[k] for k in ("prompt", "generated", "steps")}

            if frames:
                picks = sorted(
                    {0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1}
                )
                print("denoising steps:")
                for index in picks:
                    frame = frames[index]
                    text = d.decode(frame["generated_ids"]).replace("\n", " ")
                    print(
                        f"  {frame['step']:>2} | {frame['remaining']:>3} masks | "
                        f"{text[:100]}"
                    )

        if samples:
            path = self.out / "samples.json"
            path.write_text(json.dumps(samples, indent=2) + "\n")
            print("saved", path)
