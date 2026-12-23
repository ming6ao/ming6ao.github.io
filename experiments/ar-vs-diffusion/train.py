"""Train one arm of the tiny-diffusion comparison.

Both arms use the tiny-diffusion backbone, Tiny Shakespeare data, and upstream
training defaults unless a flag overrides them. The only differences are the
attention mask, the loss, and the optional learning-rate choice.

Outputs under <out>/<arch>/seed<seed>/:
    metrics.jsonl   one JSON object per evaluation
    manifest.json   configuration, hardware, FLOPs, parameter count
    last.pt         model, optimizer, scaler, RNG state (for samples/resume)
    done.json       final summary

The ``Trainer`` class exposes restore, train_step, evaluate_and_checkpoint, and
finish so the notebook can show the high-level training loop directly while the
CLI uses the same implementation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from model_loader import MODEL_FILE_ENV, install_model_override

# Install before importing modules that do `from model import ...`.
install_model_override()

from data import load_data, sample_train_batch
from evaluate import common_next_accuracy, diffusion_denoise_accuracy
from flops import mfu as compute_mfu
from flops import train_flops_per_step

CONFIG = {
    "model": {"n_layer": 6, "n_embd": 384, "n_head": 6, "block_size": 256},
    "batch_size": 64,
    "eval_batch_size": 64,
    "steps": 2000,
    "eval_every": 500,
    "lr": 3e-4,
    "eval_stride": 32,
    "denoise_windows": 1024,
    "timing_warmup": 20,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=["ar", "diffusion"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--data", default=None, help="optional path to Tiny Shakespeare data.txt")
    p.add_argument("--gpu", type=int, default=0, help="CUDA index; -1 selects CPU")
    p.add_argument("--steps", type=int, default=None, help="override optimizer steps")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=0, help="progress log interval; 0 disables")
    p.add_argument("--eval-stride", type=int, default=None)
    p.add_argument("--denoise-windows", type=int, default=None)
    p.add_argument("--timing-warmup", type=int, default=None)
    p.add_argument(
        "--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto"
    )
    p.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="override the peak used for MFU (T4/L4/A100/V100 are automatic)",
    )
    p.add_argument("--resume", action="store_true")
    return p


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def resolve_precision(requested: str, device: torch.device) -> str:
    if requested != "auto":
        return requested
    if device.type != "cuda":
        return "fp32"
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


def auto_peak_tflops(device: torch.device, precision: str) -> float | None:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device).upper()
    if "T4" in name:
        return {"fp16": 65.0, "fp32": 8.1}.get(precision)
    if "L4" in name:
        return {"bf16": 121.0, "fp16": 121.0, "fp32": 30.3}.get(precision)
    if "A100" in name:
        return {"bf16": 312.0, "fp16": 312.0, "fp32": 19.5}.get(precision)
    if "V100" in name:
        return {"fp16": 125.0, "fp32": 15.7}.get(precision)
    return None


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 2**20


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_metrics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def truncate_metrics(path: Path, keep_through_step: int) -> list[dict]:
    rows = [r for r in load_metrics(path) if int(r.get("step", 0)) <= keep_through_step]
    if path.exists():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


class Trainer:
    """One arm/seed training run with explicit checkpoint restore and save."""

    def __init__(
        self,
        arch: str,
        seed: int,
        *,
        steps: int,
        out: str | Path = "results",
        device: torch.device | str = torch.device("cpu"),
        precision: str = "auto",
        peak_tflops: float | None = None,
        log_every: int = 0,
        lr: float | None = None,
        batch_size: int | None = None,
        eval_every: int | None = None,
        eval_stride: int | None = None,
        denoise_windows: int | None = None,
        timing_warmup: int | None = None,
        data_path: str | Path | None = None,
        manifest_args: dict | None = None,
    ):
        if arch not in ("ar", "diffusion"):
            raise ValueError(f"unknown arch: {arch}")
        steps = int(steps)
        lr = CONFIG["lr"] if lr is None else lr
        batch_size = CONFIG["batch_size"] if batch_size is None else int(batch_size)
        eval_every = CONFIG["eval_every"] if eval_every is None else int(eval_every)
        eval_stride = CONFIG["eval_stride"] if eval_stride is None else int(eval_stride)
        denoise_windows = (
            CONFIG["denoise_windows"]
            if denoise_windows is None
            else int(denoise_windows)
        )
        timing_warmup = (
            CONFIG["timing_warmup"]
            if timing_warmup is None
            else int(timing_warmup)
        )
        if eval_every <= 0 or steps <= 0:
            raise ValueError("steps and eval_every must be positive")

        device = torch.device(device)
        precision = resolve_precision(precision, device)
        if precision in ("fp16", "bf16") and device.type != "cuda":
            raise ValueError(f"precision={precision} requires a CUDA device")
        if (
            precision == "bf16"
            and device.type == "cuda"
            and not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("this GPU does not support bfloat16 autocast")

        # Import the current `model` module so notebook edits are picked up.
        model_module = importlib.import_module("model")
        data = load_data(data_path)
        cfg = model_module.ModelConfig(vocab_size=data.vocab_size, **CONFIG["model"])
        run_dir = Path(out) / arch / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = model_module.build_model(cfg, arch, seed=seed).to(device)
        n_params = model_module.count_parameters(model)
        flops_per_step = train_flops_per_step(cfg, batch_size, arch)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        amp_dtype = (
            torch.float16
            if precision == "fp16"
            else torch.bfloat16
            if precision == "bf16"
            else None
        )
        use_scaler = precision == "fp16" and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

        data_gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        noise_gen = torch.Generator(device=device).manual_seed(seed + 2)

        peak = (
            peak_tflops
            if peak_tflops is not None
            else auto_peak_tflops(device, precision)
        )
        peak_source = "override" if peak_tflops is not None else "table"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        device_name = (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or "cpu"
        )

        self.arch = arch
        self.seed = seed
        self.steps = steps
        self.out = Path(out)
        self.device = device
        self.precision = precision
        self.peak = peak
        self.peak_source = peak_source
        self.peak_tflops = peak_tflops
        self.log_every = int(log_every)
        self.lr = lr
        self.batch_size = batch_size
        self.eval_every = eval_every
        self.eval_stride = eval_stride
        self.denoise_windows = denoise_windows
        self.timing_warmup = timing_warmup
        self.model_module = model_module
        self.data = data
        self.cfg = cfg
        self.run_dir = run_dir
        self.metrics_path = run_dir / "metrics.jsonl"
        self.checkpoint_path = run_dir / "last.pt"
        self.model = model
        self.n_params = n_params
        self.flops_per_step = flops_per_step
        self.optimizer = optimizer
        self.amp_dtype = amp_dtype
        self.scaler = scaler
        self.data_gen = data_gen
        self.noise_gen = noise_gen
        self.device_name = device_name
        self.model_file = os.environ.get(MODEL_FILE_ENV)
        self.manifest_args = manifest_args or {
            "arch": arch,
            "seed": seed,
            "steps": steps,
            "out": str(out),
            "precision": precision,
            "log_every": self.log_every,
            "resume": True,
        }

        # Counters for clean training-step efficiency (evaluation and
        # checkpointing happen outside these timers).
        self.start_step = 0
        self.resumed = False
        self.elapsed_step_s = 0.0
        self.timed_s = 0.0
        self.timed_steps = 0
        self.timed_tokens = 0
        self.timed_loss_tokens = 0
        self.loss_tokens_total = 0
        self.eval_s = 0.0
        self.last_metrics: dict | None = None
        self.loss_sum = 0.0
        self.loss_count = 0
        self._restored = False

    def _write_manifest(self) -> None:
        manifest = {
            "arch": self.arch,
            "seed": self.seed,
            "resumed": self.resumed,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "block_size": self.cfg.block_size,
            "lr": self.lr,
            "eval_every": self.eval_every,
            "log_every": self.log_every,
            "eval_stride": self.eval_stride,
            "denoise_windows": self.denoise_windows,
            "timing_warmup": self.timing_warmup,
            "precision": self.precision,
            "peak_tflops": self.peak,
            "peak_source": self.peak_source,
            "device": str(self.device),
            "device_name": self.device_name,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "git_commit": git_commit(),
            "model": self.cfg.to_dict(),
            "model_file": self.model_file,
            "n_params": self.n_params,
            "flops_per_step": self.flops_per_step,
            "dataset": {
                "total_chars": self.data.total_chars,
                "vocab_size": self.data.vocab_size,
                "train_chars": self.data.train.numel(),
                "val_chars": self.data.val.numel(),
                "test_chars": self.data.test.numel(),
                "train_range": self.data.train_range,
                "val_range": self.data.val_range,
                "test_range": self.data.test_range,
            },
            "optimizer": {
                "name": "AdamW",
                "lr": self.lr,
                "betas": [0.9, 0.999],
                "weight_decay": 0.01,
            },
            "args": self.manifest_args,
        }
        (self.run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def restore(self, resume: bool = True) -> int:
        """Restore ``last.pt`` when present and return the starting step."""
        if self._restored:
            return self.start_step
        self._restored = True

        if resume and self.checkpoint_path.exists():
            state = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
            if (
                state.get("arch") != self.arch
                or state.get("seed") != self.seed
                or state.get("cfg") != self.cfg.to_dict()
            ):
                raise ValueError("checkpoint does not match arch, seed, or model config")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            if self.scaler is not None and state.get("scaler"):
                self.scaler.load_state_dict(state["scaler"])
            self.start_step = int(state["step"])
            self.elapsed_step_s = float(state.get("elapsed_step_s", 0.0))
            self.timed_s = float(state.get("timed_s", 0.0))
            self.timed_steps = int(state.get("timed_steps", 0))
            self.timed_tokens = int(state.get("timed_tokens", 0))
            self.timed_loss_tokens = int(state.get("timed_loss_tokens", 0))
            self.loss_tokens_total = int(state.get("loss_tokens_total", 0))
            self.eval_s = float(state.get("eval_s", 0.0))
            # RNG state tensors are deserialized onto ``device`` by
            # map_location, but PyTorch's restore APIs require CPU byte tensors.
            self.data_gen.set_state(state["data_gen_state"].cpu())
            self.noise_gen.set_state(state["noise_gen_state"].cpu())
            torch.set_rng_state(state["torch_rng_state"].cpu())
            if self.device.type == "cuda" and state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(
                    [rng_state.cpu() for rng_state in state["cuda_rng_state"]]
                )
            self.resumed = True
            rows = truncate_metrics(self.metrics_path, self.start_step)
            self.last_metrics = rows[-1] if rows else None
            print(
                f"[{self.arch}] resumed seed={self.seed} at step {self.start_step}",
                flush=True,
            )

        self._write_manifest()

        if self.model_file:
            print(f"[{self.arch}] using edited model: {self.model_file}", flush=True)
        if self.peak is None and self.timed_steps == 0:
            print(
                f"[{self.arch}] note: no MFU peak for {self.device_name!r} / "
                f"{self.precision}; pass --peak-tflops to enable MFU.",
                flush=True,
            )
        print(
            f"[{self.arch}] seed={self.seed} params={self.n_params:,} "
            f"device={self.device_name} precision={self.precision} steps={self.steps} "
            f"batch={self.batch_size} "
            f"flops/step={self.flops_per_step / 1e12:.3f}T peak={self.peak}",
            flush=True,
        )
        if self.last_metrics is not None and self.start_step >= self.steps:
            print(
                f"[{self.arch}] already complete at step {self.start_step}",
                flush=True,
            )
        return self.start_step

    def _ensure_restored(self) -> None:
        if not self._restored:
            self.restore()

    def train_step(self, step: int) -> None:
        """Run one optimizer step, excluding evaluation and checkpointing."""
        self._ensure_restored()
        x, y, mask = sample_train_batch(
            self.data,
            self.arch,
            self.batch_size,
            self.cfg.block_size,
            self.data_gen,
            self.noise_gen,
            self.device,
            mask_fn=self.model_module.sample_diffusion_mask,
        )
        sync(self.device)
        t0 = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
            if self.amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            _, loss = self.model(x, y, mask)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        sync(self.device)
        step_s = time.perf_counter() - t0

        self.elapsed_step_s += step_s
        self.loss_sum += float(loss.detach().item())
        self.loss_count += 1
        tokens_this_step = self.batch_size * self.cfg.block_size
        loss_tokens_this_step = (
            tokens_this_step
            if self.arch == "ar"
            else int(mask.sum().item())
        )
        self.loss_tokens_total += loss_tokens_this_step
        if step > self.timing_warmup:
            self.timed_s += step_s
            self.timed_steps += 1
            self.timed_tokens += tokens_this_step
            self.timed_loss_tokens += loss_tokens_this_step

        is_eval = step % self.eval_every == 0 or step == self.steps
        if not is_eval and self.log_every and step % self.log_every == 0:
            avg_loss = self.loss_sum / max(self.loss_count, 1)
            avg_step_s = self.elapsed_step_s / step
            tok_s = step * self.batch_size * self.cfg.block_size / avg_step_s
            eta_min = (self.steps - step) * avg_step_s / 60
            print(
                f"[{self.arch}] step {step}/{self.steps} loss={avg_loss:.4f} "
                f"step_ms={1000 * avg_step_s:.1f} tok/s={tok_s:.0f} "
                f"eta={eta_min:.1f}m",
                flush=True,
            )

    def evaluate_and_checkpoint(self, step: int) -> None:
        """Evaluate, record metrics, and save ``last.pt`` at an eval step."""
        self._ensure_restored()
        is_final = step == self.steps
        eval_t0 = time.perf_counter()
        val_acc = common_next_accuracy(
            self.model,
            self.data,
            self.arch,
            "val",
            self.device,
            batch_size=CONFIG["eval_batch_size"],
            stride=self.eval_stride,
        )
        test_acc = None
        denoise_acc = None
        if is_final:
            test_acc = common_next_accuracy(
                self.model,
                self.data,
                self.arch,
                "test",
                self.device,
                batch_size=CONFIG["eval_batch_size"],
                stride=self.eval_stride,
            )
            if self.arch == "diffusion":
                denoise_acc = diffusion_denoise_accuracy(
                    self.model,
                    self.data,
                    "test",
                    device=self.device,
                    stride=max(16, self.eval_stride * 2),
                    max_windows=self.denoise_windows,
                    batch_size=CONFIG["eval_batch_size"],
                    seed=self.seed,
                )
        self.eval_s += time.perf_counter() - eval_t0

        mfu_value = compute_mfu(
            self.flops_per_step * self.timed_steps, self.timed_s, self.peak
        )
        row = {
            "arch": self.arch,
            "seed": self.seed,
            "step": step,
            "resumed": self.resumed,
            "train_loss": round(self.loss_sum / max(self.loss_count, 1), 5),
            "train_s": round(self.elapsed_step_s, 3),
            "wall_s": round(self.elapsed_step_s + self.eval_s, 1),
            "eval_s": round(self.eval_s, 3),
            "step_ms": (
                round(1000 * self.timed_s / self.timed_steps, 3)
                if self.timed_steps
                else None
            ),
            "processed_tokens_per_s": (
                round(self.timed_tokens / self.timed_s, 1)
                if self.timed_s > 0
                else None
            ),
            "loss_tokens_per_s": (
                round(self.timed_loss_tokens / self.timed_s, 1)
                if self.timed_s > 0
                else None
            ),
            "processed_tokens": step * self.batch_size * self.cfg.block_size,
            "loss_tokens": self.loss_tokens_total,
            "flops_per_step": self.flops_per_step,
            "cumulative_flops": step * self.flops_per_step,
            "timed_steps": self.timed_steps,
            "timed_s": round(self.timed_s, 3),
            "mfu": round(mfu_value, 6) if mfu_value is not None else None,
            "peak_memory_mb": round(peak_memory_mb(self.device), 1),
            "val_acc": round(val_acc, 6),
            "test_acc": round(test_acc, 6) if test_acc is not None else None,
            "denoise_acc": denoise_acc,
        }
        self.last_metrics = row
        with self.metrics_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

        mfu_text = f"{100 * mfu_value:.1f}%" if mfu_value is not None else "n/a"
        test_text = f" test={test_acc:.4f}" if test_acc is not None else ""
        print(
            f"[{self.arch}] step {step}/{self.steps} loss={row['train_loss']:.4f} "
            f"val={val_acc:.4f}{test_text} step_ms={row['step_ms']} "
            f"tok/s={row['processed_tokens_per_s']} mfu={mfu_text} "
            f"mem={row['peak_memory_mb']:.0f}MB",
            flush=True,
        )

        # Checkpoint outside the timed training step. It also makes samples and
        # resume work without a separate save command.
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": (
                self.scaler.state_dict() if self.scaler is not None else None
            ),
            "step": step,
            "cfg": self.cfg.to_dict(),
            "arch": self.arch,
            "seed": self.seed,
            "elapsed_step_s": self.elapsed_step_s,
            "timed_s": self.timed_s,
            "timed_steps": self.timed_steps,
            "timed_tokens": self.timed_tokens,
            "timed_loss_tokens": self.timed_loss_tokens,
            "loss_tokens_total": self.loss_tokens_total,
            "eval_s": self.eval_s,
            "data_gen_state": self.data_gen.get_state().cpu(),
            "noise_gen_state": self.noise_gen.get_state().cpu(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state": (
                [s.cpu() for s in torch.cuda.get_rng_state_all()]
                if self.device.type == "cuda"
                else None
            ),
        }
        torch.save(state, self.checkpoint_path)
        self.loss_sum = 0.0
        self.loss_count = 0

    def finish(self) -> None:
        """Write the final ``done.json`` summary."""
        self._ensure_restored()
        if self.last_metrics is None:
            raise RuntimeError("cannot finish without evaluation metrics")
        done = {
            **self.last_metrics,
            "n_params": self.n_params,
            "device_name": self.device_name,
            "precision": self.precision,
            "peak_tflops": self.peak,
        }
        (self.run_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n")
        print(
            f"[{self.arch}] done. test_acc={self.last_metrics.get('test_acc')}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    steps = args.steps if args.steps is not None else CONFIG["steps"]
    lr = args.lr if args.lr is not None else CONFIG["lr"]
    batch_size = args.batch_size if args.batch_size is not None else CONFIG["batch_size"]
    eval_every = args.eval_every if args.eval_every is not None else CONFIG["eval_every"]
    eval_stride = args.eval_stride if args.eval_stride is not None else CONFIG["eval_stride"]
    denoise_windows = (
        args.denoise_windows
        if args.denoise_windows is not None
        else CONFIG["denoise_windows"]
    )
    timing_warmup = (
        args.timing_warmup if args.timing_warmup is not None else CONFIG["timing_warmup"]
    )
    if eval_every <= 0 or steps <= 0:
        raise ValueError("steps and eval_every must be positive")

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    trainer = Trainer(
        args.arch,
        args.seed,
        steps=steps,
        out=args.out,
        device=device,
        precision=args.precision,
        peak_tflops=args.peak_tflops,
        log_every=args.log_every,
        lr=lr,
        batch_size=batch_size,
        eval_every=eval_every,
        eval_stride=eval_stride,
        denoise_windows=denoise_windows,
        timing_warmup=timing_warmup,
        data_path=args.data,
        manifest_args=vars(args),
    )
    start_step = trainer.restore(resume=args.resume)
    for step in range(start_step + 1, steps + 1):
        trainer.train_step(step)
        if step % trainer.eval_every == 0 or step == steps:
            trainer.evaluate_and_checkpoint(step)
    trainer.finish()


if __name__ == "__main__":
    main()
