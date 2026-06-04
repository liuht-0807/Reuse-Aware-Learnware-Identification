"""Configuration utilities for TOML loading and dataclass conversion."""

from __future__ import annotations

import copy
from dataclasses import fields
from typing import Any

from loguru import logger

from ..configurations import LILRSingleConfig


class ConfigManager:
    """Configuration manager for TOML files and typed method configs."""

    @classmethod
    def create_config_from_dict(
        cls,
        config_dict: dict[str, Any],
        cli_args: dict[str, Any] = None,
    ) -> LILRSingleConfig:
        """Create the LILRSingle method configuration from a TOML dictionary."""
        return cls._assemble_config(config_dict, cli_args)

    @classmethod
    def _assemble_config(
        cls,
        config_dict: dict[str, Any],
        cli_args: dict[str, Any] = None,
    ) -> LILRSingleConfig:
        """Assemble individual module configs into final method config."""
        cli_args = cli_args or {}
        method_defaults = LILRSingleConfig()
        module_configs = {}

        # Prepare data_dict with CLI dataset injection
        data_dict = config_dict.get("data", {})
        if "dataset" in cli_args and cli_args["dataset"]:
            data_dict["dataset"] = cli_args["dataset"]

        # Configure TrainConfig
        train_dict = config_dict.get("train", {})
        train_config = method_defaults.train
        module_configs["train"] = cls._apply_config_overrides(train_config, train_dict)

        # Configure DataConfig
        data_config = method_defaults.data
        module_configs["data"] = cls._apply_config_overrides(data_config, data_dict)

        # Configure EncoderConfig (model)
        model_dict = config_dict.get("model", {})
        encoder_config = method_defaults.model
        module_configs["model"] = cls._apply_config_overrides(encoder_config, model_dict)

        # Configure nearest-neighbor search.
        searcher_dict = config_dict.get("searcher", {})
        search_config = method_defaults.searcher
        module_configs["searcher"] = cls._apply_config_overrides(search_config, searcher_dict)

        # Configure reuser for methods that need it
        reuser_dict = config_dict.get("reuser", {})
        reuse_mode = reuser_dict.get("reuse_mode", "classic_direct")
        if reuse_mode != "classic_direct":
            raise ValueError(f"Only reuse_mode='classic_direct' is supported, got: {reuse_mode}")
        reuser_config = method_defaults.reuser
        module_configs["reuser"] = cls._apply_config_overrides(reuser_config, reuser_dict)

        # Configure ListMLE ranking loss.
        ranking_loss_dict = config_dict.get("ranking_loss", {})
        ranking_loss_config = method_defaults.ranking_loss
        module_configs["ranking_loss"] = cls._apply_config_overrides(ranking_loss_config, ranking_loss_dict)

        # Handle top-level fields
        for field in fields(LILRSingleConfig):
            if field.name in module_configs:
                continue
            if field.name in config_dict:
                module_configs[field.name] = config_dict[field.name]

        return LILRSingleConfig(**module_configs)

    @classmethod
    def _apply_config_overrides(cls, base_config, overrides: dict[str, Any]):
        """Apply configuration overrides to a dataclass instance recursively.

        Required because simple dict unpacking (SomeConfig(**config_dict)) doesn't handle
        nested dataclasses - it would assign dicts to fields expecting typed config objects.
        This method recursively converts nested dicts to proper typed config instances.
        """
        # Create a deep copy to avoid modifying the original
        updated_config = copy.deepcopy(base_config)
        for key, value in overrides.items():
            if hasattr(updated_config, key):
                current_value = getattr(updated_config, key)

                # If both current and new values are dicts, recursively apply to nested dataclass
                if hasattr(current_value, "__dict__") and isinstance(value, dict):
                    nested_updated = cls._apply_config_overrides(current_value, value)
                    setattr(updated_config, key, nested_updated)
                elif isinstance(current_value, dict) and isinstance(value, dict):
                    # Merge plain dict fields (e.g., numerical_embedding_config) instead of replacing
                    merged = current_value.copy()
                    merged.update(value)
                    setattr(updated_config, key, merged)
                else:
                    # Direct assignment for primitive values
                    setattr(updated_config, key, value)
            else:
                logger.warning(
                    "Ignoring unknown config key '{}' for {}",
                    key,
                    type(updated_config).__name__,
                )

        return updated_config
