from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class ModelConfig:
    name: str
    checkpoint_step: int
    device: str = "auto"
    cache_dir: str | None = None


@dataclass
class ExperimentConfig:
    layers: list[int]
    max_length: int
    batch_size: int


@dataclass
class PathsConfig:
    input_data: Path
    processed_data: Path
    activations: Path
    figures: Path
    logs: Path


@dataclass
class Config:
    model: ModelConfig
    experiment: ExperimentConfig
    paths: PathsConfig


def load_config(path="configs/default.yaml"):
    """Load project configuration from a YAML file."""

    with open(path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    return Config(
        model=ModelConfig(**raw["model"]),
        experiment=ExperimentConfig(**raw["experiment"]),
        paths=PathsConfig(
            **{
                key: Path(value)
                for key, value in raw["paths"].items()
            }
        ),
    )