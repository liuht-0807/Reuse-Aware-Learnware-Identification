"""Search module M_theta that maps specifications to system space.

This module implements the learnable mapping from developer specifications
to system specifications, enabling MMD-based similarity to predict reuse performance.
"""

import torch.nn as nn

from ..lib.data import StatSpec
from .encoder import Encoder


class SearchModule(nn.Module):
    """M_theta: Maps developer specifications to system specifications.

    This module transforms the original RKME specifications into a learned
    system space where MMD distance better correlates with reuse performance.
    """

    def __init__(
        self,
        user_encoder: Encoder,
    ):
        """Initialize the search module.

        Args:
            user_encoder: Encoder for user requirements/specifications.
        """
        super().__init__()
        self.user_encoder = user_encoder

    def forward(self, spec: StatSpec) -> StatSpec:
        """Transform developer specification to system specification.

        Args:
            spec: Developer specification with (Z, beta, y)

        Returns:
            System specification with transformed Z but preserved beta and y
        """
        Z_transformed = self.user_encoder(spec.Z)

        system_spec = StatSpec(
            Z=Z_transformed,
            beta=spec.beta.clone(),  # Preserve weights
            y=spec.y.clone() if spec.y is not None else None,  # Preserve labels
        )

        return system_spec
