"""Neural-network helpers used by the LILR model."""

from __future__ import annotations

import statistics
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.parameter import Parameter


class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_frequencies: int, frequency_scale: float) -> None:
        super().__init__()
        self.frequencies = Parameter(torch.normal(0.0, frequency_scale, (n_features, n_frequencies)))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError(f"PeriodicEmbeddings expects a 2D tensor, got shape {tuple(x.shape)}")
        x = 2 * torch.pi * self.frequencies[None] * x[..., None]
        return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)


class PLREmbeddings(nn.Sequential):
    """Periodic linear embeddings for numerical tabular features."""

    def __init__(
        self,
        n_features: int,
        n_frequencies: int,
        frequency_scale: float,
        d_embedding: int,
    ) -> None:
        super().__init__(
            PeriodicEmbeddings(n_features, n_frequencies, frequency_scale),
            nn.Linear(2 * n_frequencies, d_embedding),
            nn.ReLU(),
        )


def process_epoch_losses(losses: list[Tensor]) -> tuple[list[float], float]:
    losses_ = torch.stack(losses).tolist()
    return losses_, statistics.mean(losses_)


def default_zero_weight_decay_condition(
    module_name: str,
    module: nn.Module,
    parameter_name: str,
    parameter: Parameter,
) -> bool:
    del module_name, parameter
    return parameter_name.endswith("bias") or isinstance(module, nn.BatchNorm1d | nn.LayerNorm | nn.InstanceNorm1d)


def zero_wd_condition(
    module_name: str,
    module: nn.Module,
    parameter_name: str,
    parameter: Parameter,
) -> bool:
    return (
        "label_encoder" in module_name
        or "label_encoder" in parameter_name
        or default_zero_weight_decay_condition(module_name, module, parameter_name, parameter)
    )


def make_parameter_groups(
    modules: list[nn.Module],
    zero_weight_decay_condition: Callable[[str, nn.Module, str, Parameter], bool],
) -> list[dict[str, Any]]:
    parameters_info: list[tuple[Parameter, bool]] = []
    seen_param_ids = set()

    for module in modules:
        for module_name, sub_module in module.named_modules():
            for name, parameter in sub_module.named_parameters(recurse=False):
                param_id = id(parameter)
                if param_id in seen_param_ids:
                    continue
                needs_wd = not zero_weight_decay_condition(module_name, sub_module, name, parameter)
                parameters_info.append((parameter, needs_wd))
                seen_param_ids.add(param_id)

    params_with_wd = {"params": []}
    params_without_wd = {"params": [], "weight_decay": 0.0}

    for parameter, needs_wd in parameters_info:
        (params_with_wd if needs_wd else params_without_wd)["params"].append(parameter)

    return [params_with_wd, params_without_wd]


def make_optimizer(
    modules: list[nn.Module],
    train_config,
    *,
    lr_override: float | None = None,
    zero_weight_decay_condition=default_zero_weight_decay_condition,
) -> torch.optim.Optimizer:
    lr = lr_override if lr_override is not None else train_config.lr

    parameter_groups = make_parameter_groups(modules, zero_weight_decay_condition)
    return torch.optim.AdamW(
        parameter_groups,
        lr=lr,
        weight_decay=train_config.weight_decay,
    )


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config,
    n_epochs: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler:
    n_epochs = n_epochs or train_config.epochs

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=n_epochs,
        eta_min=train_config.scheduler_eta_min,
    )


def make_module(modules: dict[str, Callable[..., nn.Module]], spec, *args, **kwargs) -> nn.Module:
    if isinstance(spec, str):
        module = getattr(nn, spec, None)
        if module is None:
            module = modules[spec]
        elif spec in modules:
            raise ValueError(f"Ambiguous module spec: {spec}")
        return make_module(modules, module, *args, **kwargs)
    if isinstance(spec, dict):
        if set(spec) & set(kwargs):
            raise ValueError(f"Duplicate module kwargs: {set(spec) & set(kwargs)}")
        spec = spec.copy()
        return make_module(modules, spec.pop("type"), *args, **spec, **kwargs)
    if callable(spec):
        return spec(*args, **kwargs)
    raise ValueError(f"Unsupported module spec: {spec!r}")
