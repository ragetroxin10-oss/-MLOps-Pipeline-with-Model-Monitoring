from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/pipeline.yaml")


@dataclass(frozen=True)
class PipelineConfig:
    raw: dict[str, Any]

    @property
    def target(self) -> str:
        return str(self.raw["data"]["target"])

    @property
    def experiment_name(self) -> str:
        return str(self.raw["project"]["experiment_name"])

    @property
    def production_dir(self) -> Path:
        return Path(self.raw["registry"]["production_dir"])

    @property
    def registry_root(self) -> Path:
        return Path(self.raw["registry"]["root"])

    @property
    def monitoring_output_dir(self) -> Path:
        return Path(self.raw["monitoring"]["output_dir"])

    @property
    def random_seed(self) -> int:
        return int(self.raw["data"]["random_seed"])


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> PipelineConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        return PipelineConfig(yaml.safe_load(file))

