import torch
import torch.nn as nn
from torch import Tensor

from ..lib.deep import PLREmbeddings, make_module
from .configs import EncoderConfig
_NUM_EMBEDDING_MODULES = {
    "PLREmbeddings": PLREmbeddings,
}


class Block(nn.Module):
    def __init__(self, dims, dropouts, normalization, prenorm=True):
        super().__init__()
        self.layers = nn.Sequential(
            *([normalization(dims[0])] if prenorm else []),
            nn.Linear(dims[0], dims[1]),
            nn.ReLU(),
            nn.Dropout(dropouts[0]),
            nn.Linear(dims[1], dims[0]),
            nn.Dropout(dropouts[1]),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.layers(x)
        return x


class Encoder(nn.Module):
    """A feature encoder that processes numerical features and splits parameters for meta-learning."""

    def __init__(self, config: EncoderConfig):
        """Initializes the feature encoder for tabular data.

        Uses PLREmbeddings and residual blocks split into system (phi_sys) and task (phi_task) components.
        """
        super().__init__()
        self.config = config

        # --- Tabular Implementation ---
        # Only apply PLR embeddings to numerical features, not categorical features
        if config.num_feature_indices is not None:
            self.num_idx = config.num_feature_indices
            self.cat_idx = config.cat_feature_indices or []
        else:
            n_num = config.n_num_features if config.n_num_features is not None else config.n_features
            self.num_idx = list(range(n_num))
            self.cat_idx = list(range(n_num, config.n_features))

        n_num = len(self.num_idx)
        n_cat = len(self.cat_idx)

        if config.numerical_embedding_config and n_num > 0:
            self.numerical_embedder = make_module(
                _NUM_EMBEDDING_MODULES,
                config.numerical_embedding_config,
                n_features=n_num,
            )
            d_emb = config.numerical_embedding_config["d_embedding"]
            d_in = n_num * d_emb + n_cat
        else:
            self.numerical_embedder = None
            d_in = config.n_features

        # --- Main Projection Layer (phi_sys) ---
        self.linear = nn.Linear(d_in, config.d_main)

        # --- Core Processing Blocks (split for meta-learning) ---
        total_blocks = config.n_blocks
        n_sys_blocks = total_blocks // 2
        n_task_blocks = total_blocks - n_sys_blocks

        dropout1_value = config.dropout0 if config.dropout1 == "dropout0" else config.dropout1
        normalization_class = getattr(nn, config.normalization)

        def make_block(prenorm: bool) -> Block:
            return Block(
                dims=[config.d_main, int(config.d_main * config.d_multiplier)],
                dropouts=[config.dropout0, dropout1_value],
                normalization=normalization_class,
                prenorm=prenorm,
            )

        self.blocks_sys = nn.ModuleList([make_block(i > 0) for i in range(n_sys_blocks)])
        self.blocks_task = nn.ModuleList([make_block(i > 0 or n_sys_blocks > 0) for i in range(n_task_blocks)])
        self.norm = normalization_class(config.d_main)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of the encoder for tabular data."""
        if self.numerical_embedder is not None:
            # Extract numerical and categorical features by indices
            x_num = x[:, self.num_idx]
            # Apply PLR embedding only to numerical features
            x_num_emb = self.numerical_embedder(x_num).flatten(1)
            # Concatenate with categorical features (already encoded)
            if self.cat_idx:
                x_cat = x[:, self.cat_idx]
                x = torch.cat([x_num_emb, x_cat], dim=1)
            else:
                x = x_num_emb
        
        x = self.linear(x)

        # Pass through system blocks (phi_sys)
        for block in self.blocks_sys:
            x = x + block(x) if self.config.use_residual else block(x)

        # Pass through task blocks (phi_task)
        for block in self.blocks_task:
            x = x + block(x) if self.config.use_residual else block(x)

        return self.norm(x)
