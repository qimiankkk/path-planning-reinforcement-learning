from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AppPaths:
    root: Path = REPO_ROOT
    config_dir: Path = Path(os.getenv("WALKING_TOUR_RL_CONFIG_DIR", REPO_ROOT / "configs"))
    data_dir: Path = Path(os.getenv("WALKING_TOUR_RL_DATA_DIR", REPO_ROOT / "data"))
    checkpoint_dir: Path = Path(
        os.getenv("WALKING_TOUR_RL_CHECKPOINT_DIR", REPO_ROOT / "checkpoints")
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def project_path(path: str | Path, root: Path = REPO_ROOT) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def write_pickle(path: str | Path, data: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("wb") as f:
        pickle.dump(data, f)

