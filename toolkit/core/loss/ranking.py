"""ListMLE ranking loss for LILRSingle search-module training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from .configs import ListMLEConfig


class ListMLELoss(nn.Module):
    """ListMLE: Listwise ranking loss based on permutation likelihood.

    Maximizes the probability of the ground-truth ranking under a Plackett-Luce model.
    The loss encourages the model to produce scores that match the true relevance ordering.

    Reference:
        Xia et al. "Listwise approach to learning to rank: theory and algorithm." ICML 2008.
    """

    def __init__(self, top_k: int | None = None, higher_is_better: bool = True):
        """
        Args:
            top_k: If specified, only compute loss for top-k positions (focus on top rankings).
        """
        super().__init__()
        self.top_k = top_k
        self.higher_is_better = higher_is_better

    def forward(self, pred_scores: torch.Tensor, true_relevance: torch.Tensor) -> torch.Tensor:
        """Compute ListMLE loss.

        ListMLE formula: log P = sum_i [s_i - log(sum_{j>=i} exp(s_j))]
        Loss = -log P = sum_i [log(sum_{j>=i} exp(s_j)) - s_i]

        Implementation uses torch.logcumsumexp for numerical stability and efficiency.
        Reference: Xia et al. "Listwise approach to learning to rank" ICML 2008.

        Args:
            pred_scores: Predicted scores, shape (batch_size, list_size).
                         Higher score = higher predicted rank.
            true_relevance: Ground truth relevance/performance scores, shape (batch_size, list_size).
                            Higher relevance = better item.

        Returns:
            Scalar loss value.
        """
        batch_size, list_size = pred_scores.shape

        # Sort items by true relevance (descending) to get ground truth ordering
        _, sorted_indices = torch.sort(true_relevance, dim=1, descending=self.higher_is_better)

        # Gather predicted scores in ground truth order
        sorted_scores = torch.gather(pred_scores, dim=1, index=sorted_indices)

        # Compute log-likelihood under Plackett-Luce model
        # For each position i, we need log(sum_{j>=i} exp(s_j))
        # Strategy: flip array, compute logcumsumexp from start, then flip back
        # This gives us logsumexp for suffix [s_i, s_{i+1}, ..., s_n] at each position i

        sorted_scores_flipped = torch.flip(sorted_scores, dims=[1])

        # Compute logcumsumexp: logsumexp of [s_n], [s_{n-1}, s_n], ..., [s_1, ..., s_n]
        # torch.logcumsumexp is numerically stable and efficient (PyTorch 1.9+)
        log_cumsum_flipped = torch.logcumsumexp(sorted_scores_flipped, dim=1)

        # Flip back to get logsumexp for suffix [s_i, s_{i+1}, ..., s_n]
        log_cumsum = torch.flip(log_cumsum_flipped, dims=[1])

        # ListMLE loss = sum_i (log_cumsum_i - s_i)
        position_losses = log_cumsum - sorted_scores

        # Optionally focus on top-k positions (more important for ranking)
        if self.top_k is not None and self.top_k < list_size:
            position_losses = position_losses[:, : self.top_k]

        # Average over positions and batch
        return position_losses.mean()


def create_ranking_loss(
    config: ListMLEConfig,
) -> nn.Module:
    """Create the ListMLE loss used by the default LILRSingle run."""

    top_k = None if config.top_k is None or config.top_k <= 0 else config.top_k
    return ListMLELoss(top_k=top_k, higher_is_better=config.higher_is_better)
