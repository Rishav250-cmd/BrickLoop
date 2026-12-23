"""Load project configuration and resolve paths relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _available_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def load_config(path: str | Path = CONFIG_PATH, resolve_device: bool = True) -> dict[str, Any]:
    """Read YAML config, resolving project-relative path values to absolute paths. resolve_device=False keeps
    device "auto" (resolving it imports torch, ~0.6 s; the camera worker does that off the first-frame path)."""
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}

    # Optional overrides, e.g. to run the dashboard on an isolated demo copy:
    #   BRICKLOOP_DB=data/demo/live/hitl.db BRICKLOOP_PROTOTYPES=data/demo/live/prototypes streamlit run app/dashboard.py
    import os
    for key, env in (("db_path", "BRICKLOOP_DB"), ("prototypes_dir", "BRICKLOOP_PROTOTYPES"), ("cache_dir", "BRICKLOOP_CACHE")):
        if os.environ.get(env):
            config[key] = os.environ[env]
    for key in ("weights", "m0_weights", "db_path", "cache_dir", "prototypes_dir"):
        value = Path(config[key]).expanduser()
        config[key] = str(value if value.is_absolute() else (PROJECT_ROOT / value).resolve())
    config["datasets"] = [
        str((PROJECT_ROOT / value).resolve()) if not Path(value).is_absolute() else str(Path(value))
        for value in config["datasets"]
    ]
    if resolve_device:
        config["device"] = _available_device(config.get("device", "auto"))
    return config
