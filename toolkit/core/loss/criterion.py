"""Task-level performance scoring for simulated reuse matrices."""

from torch import Tensor

from ...lib.utils import evaluate_loss


class Criterion:
    """A unified class for calculating loss and performance metrics."""

    def __init__(self, task_type: str):
        """
        Args:
            task_type (str): The type of the task, e.g., "classification".
        """
        if task_type not in ["classification", "regression"]:
            raise ValueError(f"Unsupported task type: {task_type}")
        self.task_type = task_type

    def compute_score(
        self,
        y_pred: Tensor,
        y_true: Tensor,
        y_info: dict | None = None,
        prediction_type: str = "logits",
        weights: Tensor | None = None,
    ) -> float:
        """Compute performance score for reporting."""
        sample_weights = weights.cpu().numpy() if weights is not None else None
        return evaluate_loss(
            task_type=self.task_type,
            y_pred=y_pred,
            y_true=y_true.squeeze(-1),
            prediction_type=prediction_type,
            metric_mode="score",
            y_info=y_info,
            sample_weight=sample_weights,
        )
