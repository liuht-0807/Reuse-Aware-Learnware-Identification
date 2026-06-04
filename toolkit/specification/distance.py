import torch

from ..lib.data import StatSpec


class MMDDistance:
    def __init__(
        self,
        gamma: float,
        num_bins: int = 10,
        cond_mmd_coef: float = 1.0,
        device: str = None,
        task_type: str = None,
    ):
        self.task_type = task_type
        self.gamma = gamma
        self.num_bins = num_bins
        self.cond_mmd_coef = cond_mmd_coef

        if self.task_type not in ["classification", "regression", None]:
            raise ValueError(f"Task_type must be either 'classification' or 'regression', but got {self.task_type}")

        torch.cuda.empty_cache()
        self._device = device

    @staticmethod
    def our_torch_rbf_kernel(x1, x2, gamma) -> torch.Tensor:
        """Use pytorch to compute rbf_kernel function at faster speed.

        Parameters
        ----------
        x1 : torch.Tensor
                First vector in the rbf_kernel
        x2 : torch.Tensor
                Second vector in the rbf_kernel
        gamma : float
                Bandwidth in gaussian kernel

        Returns
        -------
        torch.Tensor
                The computed rbf_kernel value at x1, x2.
        """
        # x1 = x1.double()
        # x2 = x2.double()
        X1_norm = torch.sum(x1**2, dim=1, keepdim=True)
        X2_norm = torch.sum(x2**2, dim=1, keepdim=True)
        X12norm = X1_norm - 2 * x1 @ x2.T + X2_norm.T
        return torch.exp(-X12norm * gamma)

    def _get_params(self, spec: StatSpec):
        if not isinstance(spec, StatSpec):
            raise TypeError(f"MMDDistance expects StatSpec, got {type(spec)}")

        Z = spec.Z.to(self._device)
        beta = spec.beta.to(self._device)
        y = spec.y.to(self._device) if spec.y is not None else None

        # Ensure beta has the correct shape for outer product operations
        # Convert 1D beta [n] to column vector [n, 1] for consistent matrix operations
        if beta.dim() == 1:
            beta = beta.unsqueeze(1)

        if y is not None and y.dim() > 1:
            y = y.squeeze(-1)

        # Validation: Classification labels must be integer types
        if self.task_type == "classification" and y is not None:
            if y.dtype.is_floating_point:
                raise ValueError(
                    "MMDDistance received float labels for classification task. "
                    "Please ensure labels are cast to torch.long (int64) before passing to MMDDistance."
                )

        return Z, beta, y

    def _inner_prod(
        self,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        Z1: torch.Tensor,
        Z2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute inner product using RBF kernel and beta weights.

        Args:
            beta1: Weight vector [n] or [n, 1]
            beta2: Weight vector [m] or [m, 1]
            Z1: Feature matrix [n, d]
            Z2: Feature matrix [m, d]
        """
        # Normalize beta tensors to 2D column vectors [n, 1]
        if beta1.ndim == 1:
            beta1 = beta1.unsqueeze(1)
        if beta2.ndim == 1:
            beta2 = beta2.unsqueeze(1)

        kernel_matrix = self.our_torch_rbf_kernel(Z1, Z2, self.gamma)  # [n, m]
        beta_outer = beta1 @ beta2.mT  # [n, 1] @ [1, m] = [n, m]
        v = torch.sum(kernel_matrix * beta_outer)
        return v

    def _compute_mmd(
        self,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        Z1: torch.Tensor,
        Z2: torch.Tensor,
    ) -> torch.Tensor:
        term1 = self._inner_prod(beta1, beta1, Z1, Z1)
        term2 = self._inner_prod(beta2, beta2, Z2, Z2)
        term3 = self._inner_prod(beta1, beta2, Z1, Z2)

        return term1 + term2 - 2 * term3

    def _compute_conditioned_mmd(
        self,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        Z1: torch.Tensor,
        Z2: torch.Tensor,
        y1: torch.Tensor,
        y2: torch.Tensor,
    ) -> torch.Tensor:
        if self.task_type == "classification":
            labels = torch.unique(torch.cat([y1, y2]))
        elif self.task_type == "regression" and self.num_bins is not None:
            # Combine all labels and compute quantile edges
            all_labels = torch.cat([y1, y2])
            quantiles = torch.quantile(
                all_labels,
                torch.linspace(0, 1, self.num_bins + 1).to(all_labels.dtype).to(self._device),
            )
            labels = (quantiles[:-1] + quantiles[1:]) / 2
        else:
            raise ValueError(f"Invalid task type {self.task_type} or num_bins not provided for regression.")

        conditioned_mmd = 0.0

        if self.task_type == "classification":
            label_indices = [y1 == label for label in labels]
            target_label_indices = [y2 == label for label in labels]
        elif self.task_type == "regression":
            # Modified to include the max value in the last bin
            label_indices = []
            target_label_indices = []
            for i in range(len(quantiles) - 1):
                if i == len(quantiles) - 2:
                    label_indices.append((y1 >= quantiles[i]) & (y1 <= quantiles[i + 1]))
                    target_label_indices.append((y2 >= quantiles[i]) & (y2 <= quantiles[i + 1]))
                else:
                    label_indices.append((y1 >= quantiles[i]) & (y1 < quantiles[i + 1]))
                    target_label_indices.append((y2 >= quantiles[i]) & (y2 < quantiles[i + 1]))

        for s_idx, t_idx in zip(label_indices, target_label_indices, strict=True):
            Z1_label = Z1[s_idx]
            beta1_label = beta1[s_idx]
            Z2_label = Z2[t_idx]
            beta2_label = beta2[t_idx]

            if Z1_label.size(0) > 0 and Z2_label.size(0) > 0:
                mmd_label = self._compute_mmd(beta1_label, beta2_label, Z1_label, Z2_label)
                conditioned_mmd += mmd_label

        return conditioned_mmd

    def _pad_and_stack(
        self,
        specs: list[StatSpec],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Pad and stack variable-sized specs into batch tensors.

        Args:
            specs: List of specifications.

        Returns:
            Z_batch: (B, max_K, D) - Padded feature matrix
            beta_batch: (B, max_K, 1) - Padded weight vector (padded with 0 to mask)
            y_batch: (B, max_K) | None - Padded labels (padded with sentinel). None if no labels.
        """
        batch_size = len(specs)
        if batch_size == 0:
            return torch.empty(0), torch.empty(0), None

        # Extract components
        Z_list, beta_list, y_list = [], [], []
        for spec in specs:
            z, b, y = self._get_params(spec)
            Z_list.append(z)
            beta_list.append(b)
            if y is not None:
                y_list.append(y)

        # Determine max_K
        max_k = max(z.shape[0] for z in Z_list)
        dim = Z_list[0].shape[1]

        # Allocate batch tensors
        Z_batch = torch.zeros((batch_size, max_k, dim), device=self._device, dtype=Z_list[0].dtype)
        beta_batch = torch.zeros((batch_size, max_k, 1), device=self._device, dtype=beta_list[0].dtype)

        has_y = len(y_list) > 0
        y_batch = None
        if has_y:
            dtype = y_list[0].dtype
            # For classification, use -1. For regression, use NaN.
            sentinel = float("nan") if self.task_type == "regression" else -1
            y_batch = torch.full((batch_size, max_k), sentinel, device=self._device, dtype=dtype)

        # Fill tensors
        for i in range(batch_size):
            k = Z_list[i].shape[0]
            Z_batch[i, :k, :] = Z_list[i]
            beta_batch[i, :k, :] = beta_list[i]
            if has_y:
                y_batch[i, :k] = y_list[i]

        return Z_batch, beta_batch, y_batch

    def _batch_mmd(
        self,
        beta_user: torch.Tensor,
        Z_user: torch.Tensor,
        beta_cand: torch.Tensor,
        Z_cand: torch.Tensor,
        cached_term2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute batched MMD.

        Args:
            beta_user: (1, K_u, 1) or (B, K_u, 1) (broadcastable)
            Z_user: (1, K_u, D) or (B, K_u, D)
            beta_cand: (B, K_c, 1)
            Z_cand: (B, K_c, D)

        Returns:
            mmd_values: (B,)
        """
        # Term 1: User Self-MMD
        # shape: (1, 1, 1) or (B, 1, 1)
        # Check if scalar optimization is possible: BOTH Z and Beta must be single.
        if Z_user.size(0) == 1 and beta_user.size(0) == 1:
            term1 = self._inner_prod(beta_user.squeeze(0), beta_user.squeeze(0), Z_user.squeeze(0), Z_user.squeeze(0))
            term1 = term1.view(1)  # scalar.
        else:
            # Batched self-similarity
            # Z_user: (1, K, D) or (B, K, D), beta_user: (1, K, 1) or (B, K, 1)
            dist_u = torch.cdist(Z_user, Z_user)  # (1, K, K) or (B, K, K)
            kernel_u = torch.exp(-self.gamma * (dist_u**2))

            B = max(beta_cand.size(0), beta_user.size(0))
            if kernel_u.size(0) < B:
                kernel_u = kernel_u.expand(B, -1, -1)

            b_u = beta_user.expand(B, -1, -1) if beta_user.size(0) < B else beta_user

            # beta_u.T @ K_u @ beta_u
            term1 = torch.bmm(b_u.transpose(1, 2), torch.bmm(kernel_u, b_u)).squeeze()

        if cached_term2 is not None:
            term2 = cached_term2
        else:
            dist_c = torch.cdist(Z_cand, Z_cand)
            kernel_c = torch.exp(-self.gamma * (dist_c**2))
            term2 = torch.bmm(beta_cand.transpose(1, 2), torch.bmm(kernel_c, beta_cand)).squeeze()

        # Term 3: Cross MMD
        B = beta_cand.size(0)
        dist_cross = torch.cdist(Z_user, Z_cand)  # Native broadcasting supports (1, N, D) vs (B, M, D)
        kernel_cross = torch.exp(-self.gamma * (dist_cross**2))  # (B, K_u, K_c)

        b_u = beta_user.expand(B, -1, -1) if beta_user.size(0) < B else beta_user

        term3 = torch.bmm(
            b_u.transpose(1, 2),
            torch.bmm(kernel_cross, beta_cand),
        ).squeeze()

        return term1 + term2 - 2 * term3

    def _batch_conditioned_mmd(
        self,
        beta_user: torch.Tensor,
        Z_user: torch.Tensor,
        y_user: torch.Tensor,
        beta_cand: torch.Tensor,
        Z_cand: torch.Tensor,
        y_cand: torch.Tensor,
    ) -> torch.Tensor:
        """Compute batched conditional MMD."""
        batch_size = beta_cand.size(0)
        cond_mmd = torch.zeros(batch_size, device=self._device, dtype=beta_cand.dtype)

        if self.task_type == "classification":
            # Direct integer filtering for classification (y is guaranteed non-float)
            sentinel = -1
            valid_y_user = y_user[y_user != sentinel]
            valid_y_cand = y_cand[y_cand != sentinel]

            labels = torch.unique(torch.cat([valid_y_user, valid_y_cand]))

            for label in labels:
                # User mask for this label: (1, K_u)
                u_mask = y_user == label  # boolean tensor
                # Candidate mask: (B, K_c)
                c_mask = y_cand == label

                u_has = u_mask.any(dim=1)  # (1,) or (B,)
                c_has = c_mask.any(dim=1)  # (B,)
                # If user doesn't have this label, skip
                if not u_has:
                    continue

                # Compute MMD with masked weights
                beta_user_L = beta_user * u_mask.unsqueeze(-1).float()
                beta_cand_L = beta_cand * c_mask.unsqueeze(-1).float()

                mmd_L = self._batch_mmd(beta_user_L, Z_user, beta_cand_L, Z_cand)

                # Mask out pairs where one side is missing the label
                valid_pair_mask = u_has & c_has
                cond_mmd += mmd_L * valid_pair_mask.float()

        elif self.task_type == "regression" and self.num_bins is not None:
            # Batch-Exact Regression: Use nanquantile for pairwise binning
            # Construct Combined Y: (B, K_u + K_c)
            # Expand user y to match batch size
            y_user_expanded = y_user.expand(batch_size, -1)  # (B, K_u)
            combined_y = torch.cat([y_user_expanded, y_cand], dim=1)  # (B, K_u + K_c)

            # Calculate Pairwise Quantiles (Per Row)
            # Handle all-NaN rows by filling them with 0 before quantile if needed,
            # though nanquantile should handle them (returning NaN).
            # We then fill NaNs in quantiles to avoid further crashes.
            try:
                quantiles = torch.nanquantile(
                    combined_y, torch.linspace(0, 1, self.num_bins + 1).to(combined_y.dtype).to(self._device), dim=1
                ).T  # (B, num_bins + 1)

                if torch.isnan(quantiles).any():
                    raise ValueError(
                        "All values in at least one row of the combined labels are NaN, "
                        "preventing valid quantile computation for regression MMD."
                    )
            except AttributeError:
                # Fallback for old torch versions if nanquantile missing
                # Use User-Anchored approximation or CPU loop
                # Let's assume nanquantile exists as per plan.
                raise RuntimeError("torch.nanquantile required for exact batch regression MMD.") from None

            # Iterate Bins
            eps = 1e-6
            for i in range(self.num_bins):
                lower = quantiles[:, i : i + 1]  # (B, 1)
                upper = quantiles[:, i + 1 : i + 2]  # (B, 1)

                # Include the max value in the last bin
                if i == self.num_bins - 1:
                    upper += eps

                # Generate Masks via Broadcasting
                # y_user: (1, K_u) vs lower (B, 1) -> (B, K_u) via broadcast
                # y_cand: (B, K_c) vs lower (B, 1) -> (B, K_c)
                u_mask = (y_user >= lower) & (y_user < upper)
                c_mask = (y_cand >= lower) & (y_cand < upper)

                u_has = u_mask.any(dim=1)  # (B,)
                c_has = c_mask.any(dim=1)  # (B,)

                # Prepare Weights
                beta_user_L = beta_user * u_mask.unsqueeze(-1).float()
                beta_cand_L = beta_cand * c_mask.unsqueeze(-1).float()

                # Compute Batch MMD
                mmd_L = self._batch_mmd(beta_user_L, Z_user, beta_cand_L, Z_cand)

                cond_mmd += mmd_L * (u_has & c_has).float()

        return cond_mmd

    def precompute_cand_self_mmd(
        self,
        specs: list[StatSpec],
    ) -> torch.Tensor:
        if not specs:
            return torch.empty(0, device=self._device)
        Z_c, beta_c, _ = self._pad_and_stack(specs)
        dist_c = torch.cdist(Z_c, Z_c)
        kernel_c = torch.exp(-self.gamma * (dist_c**2))
        term2 = torch.bmm(beta_c.transpose(1, 2), torch.bmm(kernel_c, beta_c)).squeeze()
        return term2

    def _compute_total_mmd(
        self,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        Z1: torch.Tensor,
        Z2: torch.Tensor,
        y1: torch.Tensor,
        y2: torch.Tensor,
    ):
        mmd = self._compute_mmd(beta1, beta2, Z1, Z2)
        if y1 is None or y2 is None:
            return mmd
        cond_mmd = self._compute_conditioned_mmd(beta1, beta2, Z1, Z2, y1, y2)
        total_mmd = mmd + self.cond_mmd_coef * cond_mmd
        return total_mmd

    def total_mmd(
        self,
        spec_1: StatSpec,
        spec_2: StatSpec | list[StatSpec],
        batch: bool = False,
        cand_self_mmds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute total MMD (MMD + conditional MMD) between specifications."""
        if batch:
            # Prepare User Tensor (Batch=1)
            Z_u, beta_u, y_u = self._pad_and_stack([spec_1])
            # Prepare Candidate Tensor (Batch=B)
            Z_c, beta_c, y_c = self._pad_and_stack(spec_2)

            mmd = self._batch_mmd(beta_u, Z_u, beta_c, Z_c, cached_term2=cand_self_mmds)

            # Compute Conditional MMD
            cond_mmd = torch.zeros_like(mmd)
            if y_u is not None and y_c is not None:
                cond_mmd = self._batch_conditioned_mmd(beta_u, Z_u, y_u, beta_c, Z_c, y_c)

            return mmd + self.cond_mmd_coef * cond_mmd
        else:
            Z1, beta1, y1 = self._get_params(spec_1)
            Z2, beta2, y2 = self._get_params(spec_2)
            return self._compute_total_mmd(beta1, beta2, Z1, Z2, y1, y2)
