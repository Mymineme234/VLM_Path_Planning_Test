# src/datasets/base.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from .schema import Scenario


class BaseDataset(ABC):
    """Interface chung cho mọi dataset trong framework."""

    def __init__(self, name: str, root: str):
        self.name = name
        self.root = root

    @abstractmethod
    def __len__(self) -> int:
        """Số lượng scenario."""
        raise NotImplementedError

    @abstractmethod
    def get(self, index: int) -> Scenario:
        """Lấy scenario theo index."""
        raise NotImplementedError

    def __getitem__(self, index: int) -> Scenario:
        return self.get(index)

    def __iter__(self) -> Iterator[Scenario]:
        for index in range(len(self)):
            yield self.get(index)