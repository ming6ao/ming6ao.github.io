"""Load an optional alternate ``model`` module.

The notebook uses this to turn its editable model cells into the definitions
used by training subprocesses. The override is installed as ``sys.modules["model"]``
before the rest of the harness imports that module.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

MODEL_FILE_ENV = "AR_VS_DIFFUSION_MODEL_FILE"


def install_model_override(path: str | os.PathLike[str] | None = None) -> None:
    """Load ``path`` (or the env-var path) as the ``model`` module, if set."""
    raw_path = str(path) if path is not None else os.environ.get(MODEL_FILE_ENV)
    if not raw_path:
        return

    source = Path(raw_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"model override not found: {source}")
    spec = importlib.util.spec_from_file_location("model", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import model override from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["model"] = module
    spec.loader.exec_module(module)
