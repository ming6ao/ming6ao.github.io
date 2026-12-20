"""Train one model: autoregressive or masked diffusion.

The script fits the addition task from scratch and logs metrics to JSONL.
Run one worker per GPU. Use launch.py to start both models at once.

Outputs (under --out, default ./results):
    <arch>/seed<seed>/metrics.jsonl   one JSON object per evaluation
    <arch>/seed<seed>/manifest.json   run settings, GPU name, parameter count
    <arch>/seed<seed>/last.pt         model and optimizer state
    <arch>/seed<seed>/worker.log      stdout and stderr from launch.py
    <arch>/seed<seed>/done.json       final summary, written at the end
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import torch

from model import ModelConfig, build_model, count_parameters
from objectives import batch_loss
from samplers import ar_generate, diffusion_generate
from tasks import answer_len, make_split, prompt_len

PRESETS = {
    # CPU smoke test. Small shape, few steps. Runs in under a minute on a laptop.
    "smoke": dict(
        n_layers=2,
        n_heads=2,
        d_model=64,
        steps=1500,
        batch_size=128,
        lr=1e-3,
        warmup=50,
        eval_every=500,
        train_size=4000,
        eval_size=500,
    ),
    # Kaggle shape from the plan: about 30 million parameters.
    "full": dict(
        n_layers=6,
        n_heads=10,
        d_model=640,
        steps=4000,
        batch_size=256,
        lr=5e-4,
        warmup=100,
        eval_every=250,
        train_size=9000,
        eval_size=500,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), default="full")
    p.add_argument("--arch", choices=["ar", "diffusion"], required=True)
    p.add_argument("--task", default="add")
    p.add_argument("--digits", type=int, default=2, help="operand digit count")
    p.add_argument("--eval-digits", type=int, default=None,
                   help="digit count for evaluation; defaults to --digits")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=None,
                   help="CUDA device index; -1 selects the CPU")
    p.add_argument("--out", default="results")
    p.add_argument("--resume", action="store_true",
                   help="load last.pt and continue from its step")
    # Model shape.
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=10)
    p.add_argument("--d-model", type=int, default=640)
    p.add_argument("--max-seq-len", type=int, default=64)
    # Training.
    p.add_argument("--steps", type=int, default=4000,
                   help="total optimizer steps")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--train-size", type=int, default=9000)
    # Evaluation.
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--diff-steps", default=None,
                   help="comma separated step counts for diffusion eval; "
                        "defaults to 1,2,answer length")
    # Diffusion objective.
    p.add_argument("--t-min", type=float, default=1e-3)
    p.add_argument("--weighting", choices=["inv_t", "uniform"], default="inv_t")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre, _ = build_parser().parse_known_args(argv)
    parser = build_parser()
    parser.set_defaults(**PRESETS[pre.preset])
    return parser.parse_args(argv)


def lr_at(step: int, total: int, peak: float, warmup: int, ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (ratio + (1.0 - ratio) * cosine)


def cuda_index(device: torch.device) -> int:
    """Return the integer index for CUDA allocation APIs."""
    return device.index if device.index is not None else torch.cuda.current_device()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(cuda_index(device)) / 2**20


def eval_steps_for(args: argparse.Namespace, eval_digits: int) -> list[int]:
    if args.arch == "ar":
        return []
    if args.diff_steps:
        steps = sorted({int(s) for s in args.diff_steps.split(",") if s.strip()})
    else:
        steps = sorted({1, 2, answer_len(eval_digits)})
    return steps


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    arch: str,
    prompt: torch.Tensor,
    answer: torch.Tensor,
    device: torch.device,
    n_tokens: int,
    diff_steps: list[int],
    batch_size: int,
) -> dict[str, float]:
    """Exact-match accuracy on one split. Returns a dict of scores."""
    was_training = model.training
    model.eval()
    n = prompt.shape[0]
    result: dict[str, float] = {}

    def run(steps: int) -> torch.Tensor:
        correct = 0
        for i in range(0, n, batch_size):
            p = prompt[i : i + batch_size].to(device)
            a = answer[i : i + batch_size].to(device)
            if arch == "ar":
                pred = ar_generate(model, p, n_tokens, greedy=True)
            else:
                pred = diffusion_generate(model, p, n_tokens, steps, greedy=True)
            correct += int((pred == a).all(dim=1).sum().item())
        return correct / n

    if arch == "ar":
        result["acc@seq"] = run(n_tokens)
    else:
        for steps in diff_steps:
            result[f"acc@{steps}"] = run(steps)
    model.train(was_training)
    return result


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    eval_digits = args.eval_digits if args.eval_digits is not None else args.digits
    max_seq = 3 * max(args.digits, eval_digits) + 3
    if args.max_seq_len < max_seq:
        args.max_seq_len = max_seq

    if args.gpu is None:
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")
    elif args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    run_dir = Path(args.out) / args.arch / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_prompt, train_answer = make_split(
        task=args.task, digits=args.digits, split="train", size=args.train_size
    )
    eval_prompt, eval_answer = make_split(
        task=args.task, digits=eval_digits, split="test", size=args.eval_size
    )
    n_tokens = answer_len(eval_digits)
    diff_steps = eval_steps_for(args, eval_digits)

    cfg = ModelConfig(
        max_seq_len=args.max_seq_len,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
    )
    model = build_model(cfg, args.arch).to(device)
    if device.type == "cuda":
        # The allocator is initialized by the model transfer above. Resetting
        # before any GPU allocation fails on PyTorch builds with lazy init.
        torch.cuda.reset_peak_memory_stats(cuda_index(device))
    n_params = count_parameters(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    start_step = 0
    if args.resume and (run_dir / "last.pt").exists():
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])

    manifest = {
        "arch": args.arch,
        "task": args.task,
        "digits": args.digits,
        "eval_digits": eval_digits,
        "seed": args.seed,
        "preset": args.preset,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(cuda_index(device))
            if device.type == "cuda"
            else platform.processor()
        ),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "git_commit": git_commit(),
        "n_params": n_params,
        "model": cfg.to_dict(),
        "train_examples": int(train_prompt.shape[0]),
        "eval_examples": int(eval_prompt.shape[0]),
        "prompt_len": prompt_len(eval_digits),
        "answer_len": n_tokens,
        "diff_steps": diff_steps,
        "t_min": args.t_min,
        "weighting": args.weighting,
        "args": vars(args),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    metrics_path = run_dir / "metrics.jsonl"
    data_gen = torch.Generator().manual_seed(args.seed + 7)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 13)

    print(
        f"[{args.arch}] seed={args.seed} params={n_params:,} device={device} "
        f"steps={args.steps} batch={args.batch_size}",
        flush=True,
    )

    tokens_done = 0
    train_time = 0.0
    loss_sum = 0.0
    loss_count = 0
    last_metrics: dict = {}

    for step in range(start_step + 1, args.steps + 1):
        lr = lr_at(step - 1, args.steps, args.lr, args.warmup, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        idx = torch.randint(
            0, train_prompt.shape[0], (args.batch_size,), generator=data_gen
        )
        prompt = train_prompt[idx].to(device)
        answer = train_answer[idx].to(device)

        sync(device)
        t0 = time.perf_counter()
        loss = batch_loss(
            args.arch,
            model,
            prompt,
            answer,
            t_min=args.t_min,
            weighting=args.weighting,
            generator=noise_gen,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()
        sync(device)
        step_time = time.perf_counter() - t0

        train_time += step_time
        tokens_done += args.batch_size * int(prompt.shape[1] + answer.shape[1])
        loss_sum += float(loss.item())
        loss_count += 1

        if step % args.eval_every == 0 or step == args.steps:
            scores = evaluate(
                model, args.arch, eval_prompt, eval_answer, device,
                n_tokens, diff_steps, args.eval_batch_size,
            )
            primary = (
                scores["acc@seq"] if args.arch == "ar"
                else scores[f"acc@{n_tokens}"]
            )
            last_metrics = {
                "step": step,
                "elapsed_s": round(train_time, 3),
                "train_loss": round(loss_sum / max(loss_count, 1), 5),
                "lr": lr,
                "tokens_per_second": round(tokens_done / max(train_time, 1e-9), 1),
                "train_tokens": tokens_done,
                "train_flops": 6 * n_params * tokens_done,
                "peak_memory_mb": round(peak_memory_mb(device), 1),
                "acc": primary,
                **scores,
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(last_metrics) + "\n")
            print(
                f"[{args.arch}] step {step}/{args.steps} loss={last_metrics['train_loss']:.4f} "
                f"acc={primary:.4f} tok/s={last_metrics['tokens_per_second']:.0f} "
                f"mem={last_metrics['peak_memory_mb']:.0f}MB",
                flush=True,
            )
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "cfg": cfg.to_dict(),
                    "arch": args.arch,
                },
                run_dir / "last.pt",
            )
            loss_sum = 0.0
            loss_count = 0

    done = {
        **last_metrics,
        "n_params": n_params,
        "device_name": manifest["device_name"],
    }
    (run_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n")
    print(f"[{args.arch}] done. final accuracy={last_metrics.get('acc')}", flush=True)


if __name__ == "__main__":
    main()
