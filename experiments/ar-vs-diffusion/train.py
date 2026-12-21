"""Train one arm of the tiny-diffusion comparison.

Both arms use the tiny-diffusion backbone, Tiny Shakespeare data, and upstream
training defaults unless a flag overrides them. The only differences are the
attention mask, the loss, and the optional learning-rate choice.

Outputs under <out>/<arch>/seed<seed>/:
    metrics.jsonl   one JSON object per evaluation
    manifest.json   configuration, hardware, FLOPs, parameter count
    last.pt         model, optimizer, scaler, RNG state (for samples/resume)
    done.json       final summary
"""

from __future__ import annotations

import argparse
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
from model import ModelConfig, build_model, count_parameters

PRESETS = {
    # Tiny CPU check. Same code path, much smaller model and data blocks.
    "smoke": {
        "model": {"n_layer": 2, "n_embd": 64, "n_head": 2, "block_size": 64},
        "batch_size": 16,
        "eval_batch_size": 32,
        "steps": {"ar": 60, "diffusion": 60},
        "eval_every": 20,
        "lr": 3e-3,
        "eval_stride": 128,
        "denoise_windows": 128,
        "timing_warmup": 5,
    },
    # nathanrs/tiny-diffusion v2.0.0 defaults. The upstream recipe uses
    # 5,000 AR steps and 10,000 diffusion steps.
    "full": {
        "model": {"n_layer": 6, "n_embd": 384, "n_head": 6, "block_size": 256},
        "batch_size": 64,
        "eval_batch_size": 64,
        "steps": {"ar": 5000, "diffusion": 10000},
        "eval_every": 500,
        "lr": 3e-4,
        "eval_stride": 32,
        "denoise_windows": 1024,
        "timing_warmup": 20,
    },
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), default="full")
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


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_file = os.environ.get(MODEL_FILE_ENV)
    if model_file:
        print(f"[{args.arch}] using edited model: {model_file}", flush=True)
    preset = PRESETS[args.preset]
    steps = args.steps if args.steps is not None else preset["steps"][args.arch]
    lr = args.lr if args.lr is not None else preset["lr"]
    batch_size = args.batch_size if args.batch_size is not None else preset["batch_size"]
    eval_every = args.eval_every if args.eval_every is not None else preset["eval_every"]
    eval_stride = args.eval_stride if args.eval_stride is not None else preset["eval_stride"]
    denoise_windows = (
        args.denoise_windows
        if args.denoise_windows is not None
        else preset["denoise_windows"]
    )
    timing_warmup = (
        args.timing_warmup if args.timing_warmup is not None else preset["timing_warmup"]
    )
    if eval_every <= 0 or steps <= 0:
        raise ValueError("steps and eval_every must be positive")

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    precision = resolve_precision(args.precision, device)
    if precision in ("fp16", "bf16") and device.type != "cuda":
        raise ValueError(f"precision={precision} requires a CUDA device")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("this GPU does not support bfloat16 autocast")

    data = load_data(args.data)
    cfg = ModelConfig(vocab_size=data.vocab_size, **preset["model"])
    run_dir = Path(args.out) / args.arch / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    checkpoint_path = run_dir / "last.pt"

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model = build_model(cfg, args.arch, seed=args.seed).to(device)
    n_params = count_parameters(model)
    flops_per_step = train_flops_per_step(cfg, batch_size, args.arch)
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

    data_gen = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 2)

    # Counters for clean training-step efficiency (evaluation and checkpointing
    # happen outside these timers).
    start_step = 0
    resumed = False
    elapsed_step_s = 0.0
    timed_s = 0.0
    timed_steps = 0
    timed_tokens = 0
    timed_loss_tokens = 0
    loss_tokens_total = 0
    eval_s = 0.0
    last_metrics: dict | None = None

    if args.resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (
            state.get("arch") != args.arch
            or state.get("seed") != args.seed
            or state.get("cfg") != cfg.to_dict()
        ):
            raise ValueError("checkpoint does not match arch, seed, or model config")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"])
        elapsed_step_s = float(state.get("elapsed_step_s", 0.0))
        timed_s = float(state.get("timed_s", 0.0))
        timed_steps = int(state.get("timed_steps", 0))
        timed_tokens = int(state.get("timed_tokens", 0))
        timed_loss_tokens = int(state.get("timed_loss_tokens", 0))
        loss_tokens_total = int(state.get("loss_tokens_total", 0))
        eval_s = float(state.get("eval_s", 0.0))
        data_gen.set_state(state["data_gen_state"])
        noise_gen.set_state(state["noise_gen_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        resumed = True
        rows = truncate_metrics(metrics_path, start_step)
        last_metrics = rows[-1] if rows else None
        print(f"[{args.arch}] resumed seed={args.seed} at step {start_step}", flush=True)

    peak = (
        args.peak_tflops
        if args.peak_tflops is not None
        else auto_peak_tflops(device, precision)
    )
    peak_source = "override" if args.peak_tflops is not None else "table"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor() or "cpu"
    )
    manifest = {
        "arch": args.arch,
        "seed": args.seed,
        "resumed": resumed,
        "preset": args.preset,
        "steps": steps,
        "batch_size": batch_size,
        "block_size": cfg.block_size,
        "lr": lr,
        "eval_every": eval_every,
        "log_every": args.log_every,
        "eval_stride": eval_stride,
        "denoise_windows": denoise_windows,
        "timing_warmup": timing_warmup,
        "precision": precision,
        "peak_tflops": peak,
        "peak_source": peak_source,
        "device": str(device),
        "device_name": device_name,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "git_commit": git_commit(),
        "model": cfg.to_dict(),
        "model_file": model_file,
        "n_params": n_params,
        "flops_per_step": flops_per_step,
        "dataset": {
            "total_chars": data.total_chars,
            "vocab_size": data.vocab_size,
            "train_chars": data.train.numel(),
            "val_chars": data.val.numel(),
            "test_chars": data.test.numel(),
            "train_range": data.train_range,
            "val_range": data.val_range,
            "test_range": data.test_range,
        },
        "optimizer": {"name": "AdamW", "lr": lr, "betas": [0.9, 0.999], "weight_decay": 0.01},
        "args": vars(args),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if peak is None and timed_steps == 0:
        print(
            f"[{args.arch}] note: no MFU peak for {device_name!r} / {precision}; "
            "pass --peak-tflops to enable MFU.",
            flush=True,
        )

    print(
        f"[{args.arch}] seed={args.seed} params={n_params:,} device={device_name} "
        f"precision={precision} steps={steps} batch={batch_size} "
        f"flops/step={flops_per_step / 1e12:.3f}T peak={peak}",
        flush=True,
    )

    if last_metrics is not None and start_step >= steps:
        done = {
            **last_metrics,
            "n_params": n_params,
            "device_name": device_name,
            "precision": precision,
            "peak_tflops": peak,
        }
        (run_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n")
        print(f"[{args.arch}] already complete at step {start_step}", flush=True)
        return

    loss_sum = 0.0
    loss_count = 0

    for step in range(start_step + 1, steps + 1):
        x, y, mask = sample_train_batch(
            data, args.arch, batch_size, cfg.block_size, data_gen, noise_gen, device
        )
        sync(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with ctx:
            _, loss = model(x, y, mask)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        sync(device)
        step_s = time.perf_counter() - t0

        elapsed_step_s += step_s
        loss_sum += float(loss.detach().item())
        loss_count += 1
        tokens_this_step = batch_size * cfg.block_size
        loss_tokens_this_step = (
            tokens_this_step if args.arch == "ar" else int(mask.sum().item())
        )
        loss_tokens_total += loss_tokens_this_step
        if step > timing_warmup:
            timed_s += step_s
            timed_steps += 1
            timed_tokens += tokens_this_step
            timed_loss_tokens += loss_tokens_this_step

        is_final = step == steps
        if not (step % eval_every == 0 or is_final):
            if args.log_every and step % args.log_every == 0:
                avg_loss = loss_sum / max(loss_count, 1)
                avg_step_s = elapsed_step_s / step
                tok_s = step * batch_size * cfg.block_size / avg_step_s
                eta_min = (steps - step) * avg_step_s / 60
                print(
                    f"[{args.arch}] step {step}/{steps} loss={avg_loss:.4f} "
                    f"step_ms={1000 * avg_step_s:.1f} tok/s={tok_s:.0f} "
                    f"eta={eta_min:.1f}m",
                    flush=True,
                )
            continue

        eval_t0 = time.perf_counter()
        val_acc = common_next_accuracy(
            model, data, args.arch, "val", device,
            batch_size=preset["eval_batch_size"], stride=eval_stride,
        )
        test_acc = None
        denoise_acc = None
        if is_final:
            test_acc = common_next_accuracy(
                model, data, args.arch, "test", device,
                batch_size=preset["eval_batch_size"], stride=eval_stride,
            )
            if args.arch == "diffusion":
                denoise_acc = diffusion_denoise_accuracy(
                    model, data, "test", device=device,
                    stride=max(16, eval_stride * 2),
                    max_windows=denoise_windows,
                    batch_size=preset["eval_batch_size"],
                    seed=args.seed,
                )
        eval_s += time.perf_counter() - eval_t0

        mfu_value = compute_mfu(flops_per_step * timed_steps, timed_s, peak)
        row = {
            "arch": args.arch,
            "seed": args.seed,
            "step": step,
            "resumed": resumed,
            "train_loss": round(loss_sum / max(loss_count, 1), 5),
            "train_s": round(elapsed_step_s, 3),
            "wall_s": round(elapsed_step_s + eval_s, 1),
            "eval_s": round(eval_s, 3),
            "step_ms": round(1000 * timed_s / timed_steps, 3) if timed_steps else None,
            "processed_tokens_per_s": round(timed_tokens / timed_s, 1) if timed_s > 0 else None,
            "loss_tokens_per_s": round(timed_loss_tokens / timed_s, 1) if timed_s > 0 else None,
            "processed_tokens": step * batch_size * cfg.block_size,
            "loss_tokens": loss_tokens_total,
            "flops_per_step": flops_per_step,
            "cumulative_flops": step * flops_per_step,
            "timed_steps": timed_steps,
            "timed_s": round(timed_s, 3),
            "mfu": round(mfu_value, 6) if mfu_value is not None else None,
            "peak_memory_mb": round(peak_memory_mb(device), 1),
            "val_acc": round(val_acc, 6),
            "test_acc": round(test_acc, 6) if test_acc is not None else None,
            "denoise_acc": denoise_acc,
        }
        last_metrics = row
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")

        mfu_text = f"{100 * mfu_value:.1f}%" if mfu_value is not None else "n/a"
        test_text = f" test={test_acc:.4f}" if test_acc is not None else ""
        print(
            f"[{args.arch}] step {step}/{steps} loss={row['train_loss']:.4f} "
            f"val={val_acc:.4f}{test_text} step_ms={row['step_ms']} "
            f"tok/s={row['processed_tokens_per_s']} mfu={mfu_text} "
            f"mem={row['peak_memory_mb']:.0f}MB",
            flush=True,
        )

        # Checkpoint outside the timed training step. It also makes samples and
        # resume work without a separate save command.
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": step,
            "cfg": cfg.to_dict(),
            "arch": args.arch,
            "seed": args.seed,
            "elapsed_step_s": elapsed_step_s,
            "timed_s": timed_s,
            "timed_steps": timed_steps,
            "timed_tokens": timed_tokens,
            "timed_loss_tokens": timed_loss_tokens,
            "loss_tokens_total": loss_tokens_total,
            "eval_s": eval_s,
            "data_gen_state": data_gen.get_state(),
            "noise_gen_state": noise_gen.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            ),
        }
        torch.save(state, checkpoint_path)
        loss_sum = 0.0
        loss_count = 0

    assert last_metrics is not None
    done = {
        **last_metrics,
        "n_params": n_params,
        "device_name": device_name,
        "precision": precision,
        "peak_tflops": peak,
    }
    (run_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    print(f"[{args.arch}] done. test_acc={last_metrics.get('test_acc')}", flush=True)


if __name__ == "__main__":
    main()
