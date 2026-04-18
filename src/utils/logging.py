from __future__ import annotations

import logging
import logging.config
from pathlib import Path

from src.settings import REPO_ROOT, load_yaml


def configure_logging(config_path: str | Path | None = None) -> None:
    path = Path(config_path) if config_path else REPO_ROOT / "configs" / "logging.yaml"
    if path.exists():
        logging.config.dictConfig(load_yaml(path))
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

