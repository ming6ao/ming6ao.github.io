"""Run paired AR/diffusion workers sequentially on one GPU (or CPU).

For fair timing, the two arms never share the GPU concurrently. Their order is
alternated across seeds: even seeds run ar then diffusion; odd seeds reverse.
Extra arguments that launch.py does not use are passed through to train.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from model_loader import MODEL_FILE_ENV

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0, help="CUDA index; -1 selects CPU")
    p.add_argument("--seeds", default="0", help="comma separated seeds")
    p.add_argument("--archs", default="ar,diffusion", help="comma separated arms")
    p.add_argument("--out", default="results")
    p.add_argument("--steps", type=int, default=None, help="override both arms")
    p.add_argument("--ar-steps", type=int, default=None)
    p.add_argument("--diff-steps", type=int, default=None)
    p.add_argument("--model-file", default=None, help="alternate model module source")
    p.add_argument("--skip-done", action="store_true")
    return p


def run_one(cmd: list[str], log_path: Path, env: dict[str, str]) -> int:
    print("$", " ".join(shlex.quote(part) for part in cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(HERE),
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return proc.wait()


def summary_rows(out_root: Path, archs: list[str], seeds: list[int]) -> list[dict]:
    rows = []
    for arch in archs:
        for seed in seeds:
            done_path = out_root / arch / f"seed{seed}" / "done.json"
            if not done_path.exists():
                continue
            done = json.loads(done_path.read_text())
            rows.append(
                {
                    "arch": arch,
                    "seed": seed,
                    "step": done.get("step"),
                    "n_params": done.get("n_params"),
                    "val_acc": done.get("val_acc"),
                    "test_acc": done.get("test_acc"),
                    "train_s": done.get("train_s"),
                    "step_ms": done.get("step_ms"),
                    "processed_tokens_per_s": done.get("processed_tokens_per_s"),
                    "loss_tokens_per_s": done.get("loss_tokens_per_s"),
                    "mfu": done.get("mfu"),
                    "peak_memory_mb": done.get("peak_memory_mb"),
                    "precision": done.get("precision"),
                    "resumed": done.get("resumed"),
                }
            )
    return rows


def main() -> None:
    args, passthrough = build_parser().parse_known_args()
    gpu = args.gpu
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    for arch in archs:
        if arch not in ("ar", "diffusion"):
            raise SystemExit(f"unknown arch: {arch}")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if gpu >= 0 and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.model_file:
        model_file = Path(args.model_file).resolve()
        if not model_file.is_file():
            raise SystemExit(f"model file not found: {model_file}")
        env[MODEL_FILE_ENV] = str(model_file)

    failed = False
    for seed in seeds:
        order = archs if seed % 2 == 0 else list(reversed(archs))
        for arch in order:
            run_dir = out_root / arch / f"seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            steps = args.steps
            if arch == "ar" and args.ar_steps is not None:
                steps = args.ar_steps
            if arch == "diffusion" and args.diff_steps is not None:
                steps = args.diff_steps
            done_path = run_dir / "done.json"
            if args.skip_done and done_path.exists():
                done = json.loads(done_path.read_text())
                done_step = done.get("step", 0)
                if steps is None or done_step >= steps:
                    print(f"[launch] skip {arch} seed {seed}: done.json exists", flush=True)
                    continue

            cmd = [
                sys.executable,
                str(HERE / "train.py"),
                *passthrough,
                "--arch",
                arch,
                "--seed",
                str(seed),
                "--out",
                str(out_root),
                "--gpu",
                "0" if gpu >= 0 else "-1",
            ]
            if steps is not None:
                cmd += ["--steps", str(steps)]
            log_path = run_dir / "worker.log"
            print(f"[launch] seed {seed}: {arch}", flush=True)
            t0 = time.perf_counter()
            code = run_one(cmd, log_path, env)
            dt = time.perf_counter() - t0
            if code != 0:
                failed = True
                print(
                    f"[launch] {arch} seed {seed} failed with code {code}; "
                    f"see {log_path}",
                    flush=True,
                )
            else:
                print(
                    f"[launch] {arch} seed {seed} finished in {dt:.1f}s", flush=True
                )

    rows = summary_rows(out_root, archs, seeds)
    if rows:
        print("\narch       seed  step  val     test    step_ms  tok/s    MFU    params")
        for r in rows:
            mfu = f"{100 * r['mfu']:.1f}%" if r.get("mfu") is not None else "n/a"
            val = f"{r['val_acc']:.4f}" if r.get("val_acc") is not None else "-"
            test = f"{r['test_acc']:.4f}" if r.get("test_acc") is not None else "-"
            print(
                f"{r['arch']:<10} {r['seed']:>4}  {r['step']:>4}  "
                f"{val:<7} {test:<7} {r.get('step_ms') or 0:>7.1f}  "
                f"{r.get('processed_tokens_per_s') or 0:>7.0f}  {mfu:<6} "
                f"{r.get('n_params') or 0:,}"
            )
        csv_path = out_root / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {csv_path}", flush=True)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
