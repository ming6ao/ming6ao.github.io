"""Shared setup helpers for the companion notebooks.

The module uses only the Python standard library so a notebook can load it
before it installs or imports any other package.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/ming6ao/ming6ao.github.io.git"
REPO_MARKER = "astro-paper.config.ts"


def find_repo_root(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` and return the repository root, if present."""
    current = (start or Path.cwd()).resolve()
    for base in (current, *current.parents):
        if (base / REPO_MARKER).exists():
            return base
    return None


def ensure_repo(
    sparse_paths: tuple[str, ...],
    dest: str = "/content/ming6ao.github.io",
) -> Path:
    """Clone the repository into ``dest`` and sparse-checkout ``sparse_paths``."""
    repo = Path(dest)
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                REPO_URL,
                str(repo),
            ],
            check=True,
        )
    subprocess.run(
        ["git", "-C", str(repo), "sparse-checkout", "set", *sparse_paths],
        check=True,
    )
    return repo


def add_notebook_paths(repo: Path, *relative_paths: str) -> list[Path]:
    """Add existing repository paths to ``sys.path`` and return them."""
    paths = []
    for relative in relative_paths:
        path = (repo / relative).resolve()
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
        paths.append(path)
    return paths


def setup_notebook(*sparse_paths: str) -> Path:
    """Locate or clone the repository and add the requested paths to imports."""
    if not sparse_paths:
        sparse_paths = ("notebooks",)
    repo = find_repo_root()
    if repo is None:
        repo = ensure_repo(sparse_paths)
    add_notebook_paths(repo, *sparse_paths)
    return repo


def open_notebook_lab(
    experiment_dir: str,
    *,
    seeds=(0,),
    precision: str = "auto",
    **lab_kwargs,
):
    """Set up an experiment's paths and return its ``NotebookLab`` instance.

    Other companion notebooks can reuse this after loading ``_colab_setup.py``.
    """
    relative = experiment_dir.strip("/\\")
    repo = setup_notebook("notebooks", relative)
    from lab import NotebookLab

    return NotebookLab(
        repo / relative,
        seeds=seeds,
        precision=precision,
        **lab_kwargs,
    )
