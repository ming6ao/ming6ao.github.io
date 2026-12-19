"""Helpers for the T4 continuous batching benchmark notebook.

The notebook keeps the experiment settings and calls these helpers. This module
holds the install shim, the server lifecycle, the streaming client, and the
JSONL writer.
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SGLANG_VERSION = "0.4.10.post2"  # Last release with sm_75 (T4) kernels.
TRITON_VERSION = "3.4.0"  # Fixes a miscompiled fp16 tl.dot on sm_75.


def install_sglang():
    """Install SGLang and the T4 overrides. Run once, then restart the runtime."""
    import importlib.metadata as metadata
    from packaging.requirements import Requirement

    package = "sglang==" + SGLANG_VERSION
    print("Installing", package, "...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--progress-bar", "on",
         "--no-deps", package]
    )

    # Skip outlines (no Python 3.13 wheel) and flashinfer (the notebook uses
    # the Triton attention backend).
    requirements = []
    for raw in metadata.requires("sglang") or []:
        requirement = Requirement(raw)
        name = requirement.name.lower().replace("_", "-")
        if name in ("sglang", "outlines", "flashinfer-python"):
            continue
        if requirement.marker is None or any(
            requirement.marker.evaluate({"extra": extra})
            for extra in ("srt", "runtime-common")
        ):
            requirements.append(str(requirement).split(";")[0].strip())

    print("Installing dependencies (PyTorch and CUDA wheels, several GB) ...",
          flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--progress-bar", "on",
         "--upgrade-strategy", "only-if-needed"]
        + requirements
        + ["httpx", "pynvml", "pandas", "matplotlib"]
    )
    # torch 2.7.1 pins triton==3.3.1, which miscompiles fp16 tl.dot on sm_75
    # ("PassManager::run failed", fixed in 3.4.0). Override without the resolver.
    print("Installing triton==" + TRITON_VERSION, "...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-deps",
         "--progress-bar", "on", "triton==" + TRITON_VERSION]
    )
    print("installed", package, "and triton", TRITON_VERSION,
          "-- restart the runtime before importing sglang")


def ensure_sglang():
    """Install the pinned packages once, then ask for a restart."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = (
            version("sglang") == SGLANG_VERSION
            and version("triton") == TRITON_VERSION
        )
    except PackageNotFoundError:
        installed = False
    if installed:
        print("SGLang", SGLANG_VERSION, "is installed. Skip the install.")
        return
    install_sglang()


def free_port(start=30000):
    for port in range(start, start + 200):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free port")


class SglangServer:
    """One SGLang server process on GPU 0."""

    def __init__(
        self,
        model,
        max_running=None,
        radix=False,
        backend="triton",
        mem_fraction=0.85,
        cuda_graph_bs=32,
        port=None,
        log_dir="results",
    ):
        self.port = port or free_port()
        self.base = "http://127.0.0.1:%d" % self.port
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--dtype",
            "float16",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--mem-fraction-static",
            str(mem_fraction),
            "--attention-backend",
            backend,
            "--cuda-graph-max-bs",
            str(cuda_graph_bs),
        ]
        if max_running is not None:
            cmd += ["--max-running-requests", str(max_running)]
        if not radix:
            cmd += ["--disable-radix-cache"]
        self.cmd = cmd
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = str(log_dir / ("server_%d.log" % self.port))
        self.log = open(self.log_path, "w")
        # torch 2.7.1 Inductor reads CompiledKernel.launch_enter_hook, which
        # triton 3.4.0 removed. SGLang only compiles small helper ops, so run
        # them eagerly and keep triton 3.4.0 for the sm_75 attention kernel.
        env = os.environ.copy()
        env["TORCHDYNAMO_DISABLE"] = "1"
        env["TORCH_COMPILE_DISABLE"] = "1"
        self.proc = subprocess.Popen(
            cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env
        )

    def wait(self, timeout=600):
        start = time.time()
        while time.time() - start < timeout:
            if self.proc.poll() is not None:
                tail = open(self.log_path).read()[-3000:]
                raise RuntimeError("server exited\n" + tail)
            try:
                urllib.request.urlopen(self.base + "/health", timeout=2)
                for line in open(self.log_path):
                    if "max_total_num_tokens" in line or "max_running_requests" in line:
                        print("  ", line.strip()[:160])
                return self
            except Exception:
                time.sleep(2)
        raise TimeoutError("server not ready after %ds" % timeout)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()

    def __enter__(self):
        return self.wait()

    def __exit__(self, *exc):
        self.stop()


def start_server(name, **kwargs):
    """Start one SGLang server and wait for its health endpoint."""
    server = SglangServer(**kwargs)
    try:
        server.wait()
    except Exception:
        server.stop()
        raise
    print("%s ready on %s" % (name, server.base))
    return server


async def one_request(client, base, req, sem, arm):
    async with sem:
        payload = {
            "text": req["prompt"],
            "sampling_params": {
                "max_new_tokens": req["max_new_tokens"],
                "temperature": 0.0,
                "ignore_eos": True,
            },
            "stream": True,
        }
        start = time.perf_counter()
        ttft, tokens = None, 0
        async with client.stream(
            "POST", base + "/generate", json=payload
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    event = json.loads(body)
                except ValueError:
                    continue
                if ttft is None:
                    ttft = time.perf_counter() - start
                tokens = (event.get("meta_info") or {}).get("completion_tokens", tokens)
        elapsed = time.perf_counter() - start
        tokens = tokens or req["max_new_tokens"]
        return dict(
            arm=arm,
            concurrency=None,
            req=req["id"],
            ttft=ttft,
            tpot=(elapsed - ttft) / max(tokens - 1, 1) if ttft is not None else None,
            e2e=elapsed,
            useful=tokens,
            generated=tokens,
            ok=True,
        )


async def measure_arm(arm, base, requests, concurrency):
    """Keep `concurrency` requests in flight until all requests finish."""
    import httpx

    limits = httpx.Limits(
        max_connections=concurrency + 8,
        max_keepalive_connections=concurrency + 8,
    )
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=900, limits=limits) as client:
        start = time.perf_counter()
        rows = await asyncio.gather(
            *[one_request(client, base, req, sem, arm) for req in requests]
        )
        wall = time.perf_counter() - start
    for row in rows:
        row["concurrency"] = concurrency
    return dict(
        arm=arm,
        concurrency=concurrency,
        wall=wall,
        useful=sum(row["useful"] for row in rows),
        generated=sum(row["generated"] for row in rows),
        n=len(rows),
    ), rows


def write_jsonl(path, rows):
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def append_jsonl(path, rows):
    with open(path, "a") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


async def sweep(name, server, requests, levels, repeats, out_dir="results"):
    """Warm up the server, then measure each concurrency level."""
    for _ in range(2):
        await measure_arm(name, server.base, requests[:2], 1)

    runs, rows = [], []
    out_dir = Path(out_dir)
    for concurrency in levels:
        for repeat in range(repeats):
            run, batch_rows = await measure_arm(
                name, server.base, requests, concurrency
            )
            runs.append(run)
            rows.extend(batch_rows)
            ttfts = (
                sorted(row["ttft"] for row in batch_rows if row["ttft"] is not None)
                or [float("nan")]
            )
            e2es = sorted(row["e2e"] for row in batch_rows)
            print(
                f"{name:<18} conc {concurrency:2d} rep {repeat}  "
                f"{run['wall']:6.1f}s  {run['useful'] / run['wall']:7.0f} tok/s  "
                f"ttft {ttfts[len(ttfts) // 2]:5.2f}s  "
                f"e2e {e2es[len(e2es) // 2]:6.2f}s"
            )
        append_jsonl(out_dir / "runs.jsonl", runs[-repeats:])
        append_jsonl(out_dir / "requests.jsonl", rows[-repeats * len(requests):])
    return runs, rows
