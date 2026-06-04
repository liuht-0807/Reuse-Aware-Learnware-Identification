import numpy as np
import scipy.stats
import torch


def compute_spearman(distances: torch.Tensor, scores: torch.Tensor) -> float:
    """Compute Spearman correlation between distance ranks and score ranks.

    Returns negative correlation so that higher = better alignment
    (lower distance should correlate with higher score).
    """
    dist_np = distances.detach().cpu().numpy()
    score_np = scores.detach().cpu().numpy()

    if np.std(score_np) < 1e-10 or np.std(dist_np) < 1e-10:
        return 0.0

    corr, _ = scipy.stats.spearmanr(dist_np, score_np)
    return -corr if not np.isnan(corr) else 0.0


def compute_ndcg_at_k(
    distances: torch.Tensor, scores: torch.Tensor, k: int = 5, higher_is_better: bool = True
) -> float:
    """Compute NDCG@k metric.

    NDCG focuses on top-k ranking quality, which aligns with our goal:
    high-performance learnwares should be ranked near the top.

    Args:
        distances: Predicted distances (lower = better rank)
        scores: True reuse performance scores (higher = better)
        k: Top-k positions to evaluate

    Returns:
        NDCG@k score (higher = better, range [0, 1])
    """
    n = len(distances)
    k = min(k, n)

    if not higher_is_better:
        scores = -scores

    # Normalize scores to [0, 1] for valid NDCG gains
    s_min, s_max = scores.min(), scores.max()
    if s_max - s_min > 1e-10:
        scores = (scores - s_min) / (s_max - s_min)

    # Get top-k items by predicted distance (lower distance = better)
    _, top_k_indices = torch.topk(-distances, k=k, largest=True)

    # Get relevance scores for top-k items
    top_k_scores = scores[top_k_indices].cpu().numpy()

    # Compute DCG@k: sum of (2^rel_i - 1) / log2(i+1) for i in top-k
    gains = np.power(2.0, top_k_scores) - 1.0
    discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1)
    dcg = np.sum(gains * discounts)

    # Compute IDCG@k: ideal DCG with perfect ranking
    sorted_scores = np.sort(scores.cpu().numpy())[::-1]  # Descending
    ideal_gains = np.power(2.0, sorted_scores[:k]) - 1.0
    idcg = np.sum(ideal_gains * discounts)

    # NDCG = DCG / IDCG
    if idcg < 1e-10:
        return 0.0
    return float(dcg / idcg)


def compute_top_k_accuracy(
    distances: torch.Tensor, scores: torch.Tensor, k: int = 5, higher_is_better: bool = True
) -> float:
    """Compute top-k accuracy: fraction of top-k predicted items that are in true top-k.

    This metric directly measures whether high-performance learnwares are ranked near the top.

    Args:
        distances: Predicted distances (lower = better rank)
        scores: True reuse performance scores (higher = better)
        k: Top-k positions to evaluate

    Returns:
        Top-k accuracy (higher = better, range [0, 1])
    """
    n = len(distances)
    k = min(k, n)

    # Get predicted top-k (by distance)
    _, pred_top_k = torch.topk(-distances, k=k, largest=True)

    # Get true top-k (by score)
    _, true_top_k = torch.topk(scores, k=k, largest=higher_is_better)

    # Compute intersection
    pred_set = set(pred_top_k.cpu().numpy())
    true_set = set(true_top_k.cpu().numpy())
    intersection = len(pred_set & true_set)

    return float(intersection / k)
