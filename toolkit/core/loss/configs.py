"""Configuration for the ListMLE ranking loss used by LILRSingle."""

from dataclasses import dataclass


@dataclass
class ListMLEConfig:
    """Configuration for ListMLE (Listwise) ranking loss.

    ListMLE models the probability of the ground-truth permutation under
    a Plackett-Luce model.

    Reference:
        Xia et al. "Listwise approach to learning to rank: theory and algorithm." ICML 2008.
    """

    higher_is_better: bool = True
    # Top-k focus: if specified, only consider top-k positions in the ranking
    top_k: int = 5
