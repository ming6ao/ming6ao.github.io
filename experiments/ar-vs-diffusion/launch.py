"""Start one training worker per GPU, one architecture per GPU.

With two GPUs and one seed, launch.py runs the autoregressive model on GPU 0
and the diffusion model on GPU 1 at the same time. Each worker writes its own
log file, metrics file, and checkpoint.

Usage:
    python launch.py --gpus 0,1 --seeds 0,1,2 --preset full --digits 2
    python launch.py --gpus 0 --seeds 0 --preset smoke --out results_local

Every argument that launch.py does not use goes to train.py unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1", help="comma separated GPU indexes")
    parser.add_argument("--seeds", default="0", help="comma separated seeds")
    parser.add_argument(
        "--archs", default="ar,diffusion", help="comma separated architecture names"
    )
    parser.add_argument("--out", default="results")
    parser.add_argument(
        "--skip-done",
        action="store_true",
        help="skip a run when done.json already exists",
    )
    args, passthrough = parser.parse_known_args()

    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    out_root = Path(args.out)

    if len(gpus) < len(archs):
        print(
            f"note: {len(archs)} models need {len(archs)} GPUs, "
            f"only {len(gpus)} given; models share devices in turn"
        )

    failed = False

    for seed in seeds:
        procs: list[tuple[str, subprocess.Popen, Path]] = []
        for i, arch in enumerate(archs):
            gpu = gpus[i % len(gpus)]
            run_dir = out_root / arch / f"seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            if args.skip_done and (run_dir / "done.json").exists():
                print(f"[launch] skip {arch} seed {seed}: done.json exists")
                continue
            cmd = [
                sys.executable,
                str(HERE / "train.py"),
                *passthrough,
                "--arch",
                arch,
                "--seed",
                str(seed),
                "--gpu",
                "0",
                "--out",
                str(out_root),
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log_path = run_dir / "worker.log"
            log_file = log_path.open("w")
            print(
                f"[launch] seed {seed}: {arch} on GPU {gpu} "
                f"(log: {log_path})",
                flush=True,
            )
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(HERE),
            )
            procs.append((arch, proc, log_path))
        t0 = time.perf_counter()
        for arch, proc, log_path in procs:
            code = proc.wait()
            if code != 0:
                failed = True
                print(f"[launch] {arch} seed {seed} failed with code {code}. See {log_path}")
        if procs:
            print(f"[launch] seed {seed} group finished in {time.perf_counter() - t0:.1f}s")

    # Summary of every finished run.
    print("\narch       seed  step  accuracy  wall_s  tok/s      peak_MB  params")
    for arch in archs:
        for seed in seeds:
            done_path = out_root / arch / f"seed{seed}" / "done.json"
            if not done_path.exists():
                continue
            done = json.loads(done_path.read_text())
            print(
                f"{arch:<10} {seed:>4}  {done.get('step', 0):>4}  "
                f"{done.get('acc', float('nan')):>8.4f}  "
                f"{done.get('elapsed_s', 0):>6.1f}  "
                f"{done.get('tokens_per_second', 0):>6.0f}  "
                f"{done.get('peak_memory_mb', 0):>8.0f}  {done.get('n_params', 0):>8,}"
            )

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
