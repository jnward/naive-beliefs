from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Type, get_type_hints

import yaml


@dataclasses.dataclass
class NBConfig:
    features: str = "gpt2_bpe_unigram"
    alpha: float = 1.0
    temperature: float = 1.0


@dataclasses.dataclass
class TrainConfig:
    ridge_alpha_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
    batch_tokens: int = 4096


@dataclasses.dataclass
class EvalConfig:
    delta_llr_quantile: float = 0.75


@dataclasses.dataclass
class PathsConfig:
    data_dir: Path = Path("data")
    acts_dir: Path = Path("acts")
    figs_dir: Path = Path("figs")
    reports_dir: Path = Path("reports")


@dataclasses.dataclass
class ExperimentConfig:
    model: str = "gpt2-small"
    window_len_bpe: int = 192
    remove_lead_paragraph: bool = True
    nb: NBConfig = dataclasses.field(default_factory=NBConfig)
    train: TrainConfig = dataclasses.field(default_factory=TrainConfig)
    eval: EvalConfig = dataclasses.field(default_factory=EvalConfig)
    paths: PathsConfig = dataclasses.field(default_factory=PathsConfig)


def _coerce_value(field_type: Any, value: Any) -> Any:
    if dataclasses.is_dataclass(field_type) and isinstance(value, dict):
        return _dict_to_dataclass(field_type, value)
    if getattr(field_type, "__origin__", None) is tuple and isinstance(value, list):
        return tuple(value)
    if field_type is Path and isinstance(value, str):
        return Path(value)
    return value


def _dict_to_dataclass(dc_cls: Type[Any], payload: Dict[str, Any]) -> Any:
    hints = get_type_hints(dc_cls)
    init_kwargs: Dict[str, Any] = {}
    for field in dataclasses.fields(dc_cls):
        key = field.name
        if key not in payload:
            continue
        field_type = hints.get(key, field.type)
        init_kwargs[key] = _coerce_value(field_type, payload[key])
    return dc_cls(**init_kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    payload = payload or {}
    return _dict_to_dataclass(ExperimentConfig, payload)


__all__ = [
    "ExperimentConfig",
    "NBConfig",
    "TrainConfig",
    "EvalConfig",
    "PathsConfig",
    "load_config",
]
