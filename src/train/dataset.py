from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from src.routing.schemas import RoutingInstance
from src.utils.io import read_pickle


class PickleInstanceDataset(Dataset):
    def __init__(self, paths: list[str | Path]) -> None:
        self.paths = [Path(path) for path in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> RoutingInstance:
        return read_pickle(self.paths[index])

