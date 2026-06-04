import os

import numpy as np
import torch
from learnware.learnware.base import BaseModel
from learnware.specification import (
    RegularStatSpecification,
    RKMETableSpecification,
    generate_rkme_table_spec,
)
from learnware.utils import allocate_cuda_idx, choose_device

from ..lib.utils import load_json, save_json, set_seed


class LabeledSpecification(RegularStatSpecification):
    def __init__(
        self,
        gamma: float = 0.1,
        cuda_idx: int = None,
        task_type: str = "regression",
        init_type: str = "kmeans",
    ):
        self.gamma = gamma
        self.cuda_idx = cuda_idx
        self.task_type = task_type
        self.init_type = init_type
        if self.init_type != "kmeans":
            raise ValueError("The open-source core release supports init_type='kmeans' only.")

        self._cuda_idx = cuda_idx if cuda_idx is not None else allocate_cuda_idx()
        torch.cuda.empty_cache()
        self._device = choose_device(cuda_idx=self._cuda_idx)

        # NOTE: must be initialized as None to load existing labeled specifications
        # otherwise self.get_states() won't contain rkme & y terms
        self.rkme = None  # type: RKMETableSpecification
        self.y = None  # type: torch.Tensor

        super().__init__(type=self.__class__.__name__)

    def generate_stat_spec_from_data(
        self,
        X: np.ndarray,
        model: BaseModel,
        K: int = 50,
        step_size: float = 0.1,
        steps: int = 3,
        nonnegative_beta: bool = True,
        reduce: bool = True,
        X_emb: np.ndarray | None = None,
    ):
        set_seed(0)
        self._generate_with_kmeans(
            X=X,
            model=model,
            K=K,
            step_size=step_size,
            steps=steps,
            nonnegative_beta=nonnegative_beta,
            reduce=reduce,
        )

    def _generate_with_kmeans(
        self,
        X: np.ndarray,
        model: BaseModel,
        K: int,
        step_size: float,
        steps: int,
        nonnegative_beta: bool,
        reduce: bool,
    ):
        """Original k-means based initialization."""
        basic_rkme = generate_rkme_table_spec(
            X=X,
            gamma=self.gamma,
            reduced_set_size=K,
            step_size=step_size,
            steps=steps,
            nonnegative_beta=nonnegative_beta,
            reduce=reduce,
            cuda_idx=self._cuda_idx,
        )

        X_reduced = basic_rkme.get_z()
        y_pred = model.predict(X_reduced)

        if self.task_type == "classification":
            y_pred = torch.tensor(y_pred.reshape(-1), device=self._device).long()
        else:
            y_pred = torch.tensor(y_pred.reshape(-1), device=self._device).float()

        self.rkme = basic_rkme
        self.y = y_pred

    def get_z(self):
        return self.rkme.get_z()

    def get_beta(self):
        return self.rkme.get_beta()

    def get_y(self):
        return self.y.detach().cpu().numpy()

    def save(self, file_path: str):
        save_path = file_path
        rkme_to_save = self.get_states()
        rkme_states = rkme_to_save["rkme"].get_states()

        if torch.is_tensor(rkme_states["z"]):
            rkme_states["z"] = rkme_states["z"].detach().cpu().numpy()
        rkme_states["z"] = rkme_states["z"].tolist()

        if torch.is_tensor(rkme_states["beta"]):
            rkme_states["beta"] = rkme_states["beta"].detach().cpu().numpy()
        rkme_states["beta"] = rkme_states["beta"].tolist()

        rkme_to_save["rkme"] = rkme_states
        rkme_to_save["y"] = rkme_to_save["y"].detach().cpu().numpy().tolist()

        save_json(save_path, rkme_to_save, indent=None, separators=(",", ":"))

    def load(self, file_path: str):
        load_path = file_path
        if os.path.exists(load_path):
            rkme_loaded = load_json(load_path)

            rkme_loaded["rkme"]["z"] = torch.tensor(rkme_loaded["rkme"]["z"])  # , device=self._device)
            rkme_loaded["rkme"]["beta"] = torch.tensor(rkme_loaded["rkme"]["beta"])  # , device=self._device)
            rkme_loaded["y"] = torch.tensor(rkme_loaded["y"])  # , device=self._device)

            rkme = RKMETableSpecification()
            for state, value in rkme_loaded.items():
                if state in self.get_states():
                    if state == "rkme":
                        for k, v in value.items():
                            if k == "type" and v != rkme.type:
                                raise TypeError(
                                    f"The type of loaded RKME ({v}) is different from the expected type ({rkme.type})!"
                                )
                            setattr(rkme, k, v)
                        setattr(self, state, rkme)
                    elif state == "type" and value != self.type:
                        raise TypeError(
                            f"The type of loaded RKME ({value}) is different from the expected type ({self.type})!"
                        )
                    else:
                        setattr(self, state, value)
