import codecs
import json
import os

import numpy as np
import torch
from learnware.reuse.utils import fill_data_with_mean
from learnware.specification import RegularStatSpecification
from learnware.specification.regular.table.rkme import rkme_solve_qp, torch_rbf_kernel
from learnware.utils import allocate_cuda_idx, choose_device
from loguru import logger

from ..lib.utils import save_json, set_seed


class CLSRKMETableSpecification(RegularStatSpecification):
    def __init__(
        self,
        gamma: float = 0.1,
        cond_mmd_coef: float = 1,
        cuda_idx: int = None,
        init_type: str = "kmeans",
    ):
        self.z = None
        self.beta = None
        self.y = None
        self.gamma = gamma
        self.cond_mmd_coef = cond_mmd_coef
        self.cuda_idx = cuda_idx
        self.init_type = init_type
        if self.init_type != "kmeans":
            raise ValueError("The open-source core release supports init_type='kmeans' only.")

        self._cuda_idx = cuda_idx if cuda_idx is not None else allocate_cuda_idx()
        torch.cuda.empty_cache()
        self._device = choose_device(cuda_idx=self._cuda_idx)
        super().__init__(type=self.__class__.__name__)

    def get_beta(self) -> np.ndarray:
        return self.beta.detach().cpu().numpy()

    def get_z(self) -> np.ndarray:
        return self.z.detach().cpu().numpy()

    def get_y(self) -> np.ndarray:
        return self.y.detach().cpu().numpy()

    def generate_stat_spec_from_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        K: int = 100,
        step_size: float = 0.1,
        steps: int = 3,
        nonnegative_beta: bool = True,
        reduce: bool = True,
        X_emb: np.ndarray | None = None,
    ):
        set_seed(0)

        alpha = None
        self.num_points = X.shape[0]
        K = max(1, self.num_points * 2 // 3) if K >= self.num_points else K
        X_shape = X.shape
        Z_shape = tuple([K] + list(X_shape)[1:])

        X = fill_data_with_mean(X)
        X, y, X_emb = self.reorder_samples(X, y, X_emb)

        if not reduce:
            self.z, self.y = X, y
            self.beta = 1 / self.num_points * np.ones(self.num_points)
            self.z = torch.from_numpy(self.z).double().to(self._device)
            self.beta = torch.from_numpy(self.beta).double().to(self._device)
            self.y = torch.from_numpy(self.y).to(self._device)
            return

        self._init_z_and_y_by_kmeans(X, y, K)
        self._update_beta(X, y, nonnegative_beta)

        # Alternating optimize Z and beta
        for _i in range(steps):
            self._update_z(alpha, X, y, step_size)
            self._update_beta(X, y, nonnegative_beta)

        self.z = self.z.reshape(Z_shape)

    def generate_stat_spec_from_ssl_data(
        self,
        X_full: np.ndarray,
        X_label: np.ndarray,
        y: np.ndarray,
        K: int = 100,
        step_size: float = 0.1,
        steps: int = 10,
        nonnegative_beta: bool = True,
        reduce: bool = True,
        X_emb: np.ndarray | None = None,
    ):
        set_seed(0)

        alpha_1 = None
        alpha_2 = None
        self.num_points = X_full.shape[0]
        self.num_points_label = X_label.shape[0]
        if K >= self.num_points:
            K_original = K
            K = max(1, self.num_points * 2 // 3) if K >= self.num_points else K
            logger.warning(f"K is too large for X_full, reset K from {K_original} to {K}.")

        if K > self.num_points_label:
            K = int(self.num_points_label)
            logger.warning(f"K is too large for X_label, reset K from {K_original} to {K}.")

        X_label_shape = X_label.shape
        Z_shape = tuple([K] + list(X_label_shape)[1:])

        X_full = fill_data_with_mean(X_full)
        X_label = fill_data_with_mean(X_label)
        X_label, y, X_emb = self.reorder_samples(X_label, y, X_emb)

        if not reduce:
            self.z, self.y = X_label, y
            self.beta = 1 / self.num_points_label * np.ones(self.num_points_label)
            self.z = torch.from_numpy(self.z).double().to(self._device)
            self.beta = torch.from_numpy(self.beta).double().to(self._device)
            self.y = torch.from_numpy(self.y).to(self._device)
            return

        self._init_z_and_y_by_kmeans(X_label, y, K)
        self._update_beta_ssl(X_full, X_label, y, nonnegative_beta)

        # Alternating optimize Z and beta
        for _i in range(steps):
            self._update_z_ssl(alpha_1, alpha_2, X_full, X_label, y, step_size)
            self._update_beta_ssl(X_full, X_label, y, nonnegative_beta)

        self.z = self.z.reshape(Z_shape)

    @staticmethod
    def reorder_samples(X: np.ndarray, y: np.ndarray, X_emb: np.ndarray | None = None):
        """Reorder samples in X based on the labels in y

        Parameters
        ----------
        X : np.ndarray
            The input feature array.
        y : np.ndarray
            The target labels array, which should contain integer labels.

        Returns
        -------
        np.ndarray
            The rearranged array of features where samples are ordered
            by the ascending order of labels in y.
        """

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same length.")

        # Compute indices for sorting based on labels in y
        sorted_indices = np.argsort(y)
        sorted_X, sorted_y = X[sorted_indices], y[sorted_indices]

        return sorted_X, sorted_y, X_emb[sorted_indices] if X_emb is not None else None

    def _init_z_and_y_by_kmeans(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        K: int,
    ):
        if isinstance(X, np.ndarray):
            X = X.astype("float32")
            X = torch.from_numpy(X)

        if isinstance(y, np.ndarray):
            y = y.astype("int64")
            y = torch.from_numpy(y)

        X = X.to(self._device)
        y = y.to(self._device)

        try:
            from fast_pytorch_kmeans import KMeans
        except ModuleNotFoundError:
            raise ModuleNotFoundError("RKMETableSpecification requires the fast_pytorch_kmeans package.") from None

        # Determine the class ratios and the number of samples per class in the new dataset
        unique_classes, class_counts = torch.unique(y, return_counts=True)
        n_classes = len(unique_classes)

        # Ensure K is achievable given available samples
        max_possible_k = class_counts.sum().item()
        if K > max_possible_k:
            logger.warning(f"Requested K={K} exceeds total samples={max_possible_k}. Using K={max_possible_k}.")
            K = max_possible_k

        # Allocate at least 1 centroid per class (if class has samples), then distribute remainder by proportion
        samples_per_class = torch.ones(n_classes, dtype=torch.int, device=self._device)
        remaining_k = K - n_classes

        if remaining_k > 0:
            # Distribute remaining centroids proportionally
            proportions = class_counts / class_counts.sum()
            extra_samples = (proportions * remaining_k).floor().int()
            samples_per_class += extra_samples

            # Distribute leftover to classes with most samples
            leftover = K - samples_per_class.sum().item()
            if leftover > 0:
                _, sorted_indices = torch.sort(class_counts, descending=True)
                for i in range(leftover):
                    samples_per_class[sorted_indices[i % n_classes]] += 1
        elif remaining_k < 0:
            # K < n_classes: can't give every class a centroid, prioritize larger classes
            logger.warning(f"K={K} < n_classes={n_classes}. Some classes will have no centroids.")
            samples_per_class = torch.zeros(n_classes, dtype=torch.int, device=self._device)
            _, sorted_indices = torch.sort(class_counts, descending=True)
            for i in range(K):
                samples_per_class[sorted_indices[i]] = 1

        # Ensure no class is assigned more centroids than its sample count
        samples_per_class = torch.minimum(samples_per_class, class_counts.int())

        labels_per_class = []
        centroids_per_class = []

        # Perform K-means within each class
        for cls, num_samples in zip(unique_classes, samples_per_class, strict=True):
            cls_samples = X[y == cls]
            if min(cls_samples.shape[0], num_samples) <= 0:
                logger.warning(
                    f"Class {cls} has {cls_samples.shape[0]} samples to allocate {num_samples} centroids. Skipping this class."
                )
                continue

            kmeans = KMeans(n_clusters=num_samples, mode="euclidean", max_iter=100, verbose=0)
            kmeans.fit(cls_samples)
            centroids_per_class.append(kmeans.centroids.double())
            labels_per_class.extend([cls] * num_samples)

        self.z = torch.cat(centroids_per_class, dim=0).double()
        self.y = torch.tensor(labels_per_class).to(self._device)

        # Warn if actual centroids differ from requested K (can happen with small classes)
        if len(self.z) != K:
            logger.warning(
                f"Actual centroids ({len(self.z)}) differs from requested K ({K}) due to class size constraints."
            )

    def _update_beta(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        nonnegative_beta: bool = True,
    ):
        """Fix Z and update beta using its closed-form solution.

        Parameters
        ----------
        X : np.ndarray or torch.tensor
            Raw data in np.ndarray format or torch.tensor format.
        nonnegative_beta : bool, optional
            True if weights for the reduced set are intended to be kept non-negative, by default False.
        """
        Z = self.z
        if not torch.is_tensor(Z):
            Z = torch.from_numpy(Z)
        Z = Z.to(self._device).double()

        if not torch.is_tensor(X):
            X = torch.from_numpy(X)
        X = X.to(self._device).double()

        K = torch_rbf_kernel(Z, Z, gamma=self.gamma).to(self._device)
        Z_len_list = self._get_cls_num_list(self.y)
        K_block = self._block_rbf_kernel_matrix(K=K, col_len_list=Z_len_list, row_len_list=Z_len_list)
        K += self.cond_mmd_coef * K_block

        C = torch_rbf_kernel(Z, X, gamma=self.gamma).to(self._device)
        X_len_list = self._get_cls_num_list(y)
        C_block = self._block_rbf_kernel_matrix(K=C, col_len_list=X_len_list, row_len_list=Z_len_list)
        C += self.cond_mmd_coef * C_block
        C = torch.sum(C, dim=1) / X.shape[0]

        if nonnegative_beta:
            beta, _ = rkme_solve_qp(K, C)
            beta = beta.to(self._device)
        else:
            beta = torch.linalg.inv(K + torch.eye(K.shape[0]).to(self._device) * 1e-5) @ C

        self.beta = beta

    def _update_beta_ssl(
        self,
        X_full: np.ndarray | torch.Tensor,
        X_label: np.ndarray | torch.Tensor,
        y_label: np.ndarray | torch.Tensor,
        nonnegative_beta: bool = True,
    ):
        Z = self.z
        if not torch.is_tensor(Z):
            Z = torch.from_numpy(Z)
        Z = Z.to(self._device).double()

        if not torch.is_tensor(X_full):
            X_full = torch.from_numpy(X_full)
        X_full = X_full.to(self._device).double()

        if not torch.is_tensor(X_label):
            X_label = torch.from_numpy(X_label)
        X_label = X_label.to(self._device).double()

        if not torch.is_tensor(y_label):
            y_label = torch.from_numpy(y_label)
        y_label = y_label.to(self._device)

        K = torch_rbf_kernel(Z, Z, gamma=self.gamma).to(self._device)
        Z_len_list = self._get_cls_num_list(self.y)
        K_block = self._block_rbf_kernel_matrix(K=K, col_len_list=Z_len_list, row_len_list=Z_len_list)
        K += self.cond_mmd_coef * K_block

        C1 = torch_rbf_kernel(Z, X_full, gamma=self.gamma).to(self._device)
        C1 = torch.sum(C1, dim=1) / X_full.shape[0]
        C2 = torch_rbf_kernel(Z, X_label, gamma=self.gamma).to(self._device)
        X_len_list = self._get_cls_num_list(y_label)
        C2_block = self._block_rbf_kernel_matrix(K=C2, col_len_list=X_len_list, row_len_list=Z_len_list)
        C2_block = torch.sum(C2_block, dim=1) / X_label.shape[0]
        C = C1 + self.cond_mmd_coef * C2_block

        if nonnegative_beta:
            beta, _ = rkme_solve_qp(K, C)
            beta = beta.to(self._device)
        else:
            beta = torch.linalg.inv(K + torch.eye(K.shape[0]).to(self._device) * 1e-5) @ C

        self.beta = beta

    def _update_z(
        self,
        alpha: float,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        step_size: float,
    ):
        """Fix beta and update Z using gradient descent.

        Parameters
        ----------
        alpha : int
            Normalization factor.
        X : np.ndarray or torch.tensor
            Raw data in np.ndarray format or torch.tensor format.
        step_size : float
            Step size for gradient descent.
        """
        gamma = self.gamma
        Z = self.z
        Z_y = self.y
        beta = self.beta

        if not torch.is_tensor(Z):
            Z = torch.from_numpy(Z)
        Z = Z.to(self._device).double()

        if not torch.is_tensor(beta):
            beta = torch.from_numpy(beta)
        beta = beta.to(self._device).double()

        if not torch.is_tensor(X):
            X = torch.from_numpy(X)
        X = X.to(self._device).double()

        if not torch.is_tensor(y):
            y = torch.from_numpy(y)
        y = y.to(self._device).double()

        grad_Z = torch.zeros_like(Z)

        for i in range(Z.shape[0]):
            z_i = Z[i, :].reshape(1, -1)
            z_i_label = Z_y[i]

            matched_Z = 1.0 + self.cond_mmd_coef * (Z_y == z_i_label).double()
            matched_X = 1.0 + self.cond_mmd_coef * (y == z_i_label).double()

            term_1 = (matched_Z * beta * torch_rbf_kernel(z_i, Z, gamma)) @ (z_i - Z)
            if alpha is not None:
                term_2 = -alpha * (matched_X * torch_rbf_kernel(z_i, X, gamma)) @ (z_i - X)
            else:
                term_2 = -(matched_X * torch_rbf_kernel(z_i, X, gamma) / self.num_points) @ (z_i - X)
            grad_Z[i, :] = -4 * gamma * beta[i] * (term_1 + term_2)

        Z -= step_size * grad_Z
        self.z = Z

    def _update_z_ssl(
        self,
        alpha_1: float,
        alpha_2: float,
        X_full: np.ndarray | torch.Tensor,
        X_label: np.ndarray | torch.Tensor,
        y_label: np.ndarray | torch.Tensor,
        step_size: float,
    ):
        gamma = self.gamma
        Z = self.z
        Z_y = self.y
        beta = self.beta

        if not torch.is_tensor(Z):
            Z = torch.from_numpy(Z)
        Z = Z.to(self._device).double()

        if not torch.is_tensor(beta):
            beta = torch.from_numpy(beta)
        beta = beta.to(self._device).double()

        if not torch.is_tensor(X_full):
            X_full = torch.from_numpy(X_full)
        X_full = X_full.to(self._device).double()

        if not torch.is_tensor(X_label):
            X_label = torch.from_numpy(X_label)
        X_label = X_label.to(self._device).double()

        if not torch.is_tensor(y_label):
            y_label = torch.from_numpy(y_label)
        y_label = y_label.to(self._device)

        grad_Z = torch.zeros_like(Z)

        for i in range(Z.shape[0]):
            z_i = Z[i, :].reshape(1, -1)
            z_i_label = Z_y[i]

            matched_Z = 1.0 + self.cond_mmd_coef * (Z_y == z_i_label).double()
            matched_X_label = self.cond_mmd_coef * (y_label == z_i_label).double()

            term_1 = (matched_Z * beta * torch_rbf_kernel(z_i, Z, gamma)) @ (z_i - Z)
            if alpha_1 is not None:
                term_2 = -alpha_1 * torch_rbf_kernel(z_i, X_full, gamma) @ (z_i - X_full)
            else:
                term_2 = -torch_rbf_kernel(z_i, X_full, gamma) / self.num_points @ (z_i - X_full)
            if alpha_2 is not None:
                term_3 = -alpha_2 * matched_X_label * torch_rbf_kernel(z_i, X_label, gamma) @ (z_i - X_label)
            else:
                term_3 = -torch_rbf_kernel(z_i, X_label, gamma) / self.num_points_label @ (z_i - X_label)

            grad_Z[i, :] = -4 * gamma * beta[i] * (term_1 + term_2 + term_3)

        Z -= step_size * grad_Z
        self.z = Z

    @staticmethod
    def _get_cls_num_list(y: np.ndarray | torch.Tensor):
        """
        Get the number of samples for each class in the input labels.
        """
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y)
        if not torch.is_tensor(y):
            raise ValueError("Input labels must be a numpy array or a PyTorch tensor.")

        _, class_counts = torch.unique(y, return_counts=True)
        class_num_list = class_counts.tolist()

        return class_num_list

    @staticmethod
    def _block_rbf_kernel_matrix(
        K: np.ndarray | torch.Tensor,
        col_len_list: list[int],
        row_len_list: list[int],
    ):
        if isinstance(K, np.ndarray):
            K = torch.from_numpy(K)
        assert sum(col_len_list) == K.size(1), "Column length list does not match kernel matrix dimensions"
        assert sum(row_len_list) == K.size(0), "Row length list does not match kernel matrix dimensions"

        # List to store block matrices
        blocks = []

        col_start = 0
        row_start = 0

        for col_len, row_len in zip(col_len_list, row_len_list, strict=True):
            # Extract the block
            block = K[row_start : row_start + row_len, col_start : col_start + col_len]
            blocks.append(block)
            # Update the starting indices
            col_start += col_len
            row_start += row_len

        block_diag_matrix = torch.block_diag(*blocks)

        return block_diag_matrix

    def save(self, filepath: str):
        """Save the computed RKME specification to a specified path in JSON format.

        Parameters
        ----------
        filepath : str
            The specified saving path.
        """
        save_path = filepath
        rkme_to_save = self.get_states()
        if torch.is_tensor(rkme_to_save["z"]):
            rkme_to_save["z"] = rkme_to_save["z"].detach().cpu().numpy()
        rkme_to_save["z"] = rkme_to_save["z"].tolist()
        if torch.is_tensor(rkme_to_save["beta"]):
            rkme_to_save["beta"] = rkme_to_save["beta"].detach().cpu().numpy()
        rkme_to_save["beta"] = rkme_to_save["beta"].tolist()
        if torch.is_tensor(rkme_to_save["y"]):
            rkme_to_save["y"] = rkme_to_save["y"].detach().cpu().numpy()
        rkme_to_save["y"] = rkme_to_save["y"].tolist()
        save_json(save_path, rkme_to_save, indent=None, separators=(",", ":"))

    def load(self, filepath: str) -> bool:
        """Load a RKME specification file in JSON format from the specified path.

        Parameters
        ----------
        filepath : str
            The specified loading path.

        Returns
        -------
        bool
            True if the RKME is loaded successfully.
        """
        # Load JSON file:
        load_path = filepath
        if os.path.exists(load_path):
            with codecs.open(load_path, "r", encoding="utf-8") as fin:
                obj_text = fin.read()
            rkme_load = json.loads(obj_text)
            rkme_load["z"] = torch.from_numpy(np.array(rkme_load["z"]))
            rkme_load["beta"] = torch.from_numpy(np.array(rkme_load["beta"]))
            rkme_load["y"] = torch.from_numpy(np.array(rkme_load["y"]))

            for d in self.get_states():
                if d in rkme_load.keys():
                    if d == "type" and rkme_load[d] != self.type:
                        raise TypeError(
                            f"The type of loaded RKME ({rkme_load[d]}) is different from the expected type ({self.type})!"
                        )
                    setattr(self, d, rkme_load[d])
