# src/datasets/registry.py

from __future__ import annotations

from typing import Dict, Type

from .base import BaseDataset


class DatasetRegistry:
    """Registry ánh xạ dataset name -> dataset class."""

    _datasets: Dict[str, Type[BaseDataset]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        dataset_class: Type[BaseDataset],
    ) -> None:
        """Đăng ký một dataset."""

        if name in cls._datasets:
            raise ValueError(
                f"Dataset '{name}' is already registered."
            )

        cls._datasets[name] = dataset_class

    @classmethod
    def get(cls, name: str) -> Type[BaseDataset]:
        """Lấy dataset class theo tên."""

        if name not in cls._datasets:
            available = ", ".join(sorted(cls._datasets))

            raise KeyError(
                f"Unknown dataset '{name}'. "
                f"Available datasets: [{available}]"
            )

        return cls._datasets[name]

    @classmethod
    def create(
        cls,
        name: str,
        **kwargs,
    ) -> BaseDataset:
        """Khởi tạo dataset đã đăng ký."""

        dataset_class = cls.get(name)

        return dataset_class(**kwargs)

    @classmethod
    def available(cls) -> list[str]:
        """Danh sách dataset đã đăng ký."""

        return sorted(cls._datasets.keys())


def register_dataset(name: str):
    """Decorator tiện lợi để đăng ký dataset."""

    def decorator(dataset_class: Type[BaseDataset]):
        DatasetRegistry.register(name, dataset_class)
        return dataset_class

    return decorator