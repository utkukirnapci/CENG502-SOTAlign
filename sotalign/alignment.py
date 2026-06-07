"""Linear teacher fitting for SOTAlign."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LinearTeacher:
    image_mean: torch.Tensor
    text_mean: torch.Tensor
    image_projection: torch.Tensor
    text_projection: torch.Tensor
    normalize_output: bool = True

    def to(self, device: torch.device | str) -> "LinearTeacher":
        return LinearTeacher(
            image_mean=self.image_mean.to(device),
            text_mean=self.text_mean.to(device),
            image_projection=self.image_projection.to(device),
            text_projection=self.text_projection.to(device),
            normalize_output=self.normalize_output,
        )

    def transform_image(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.image_mean.to(x.device)) @ self.image_projection.to(x.device)
        return F.normalize(z, dim=1) if self.normalize_output else z

    def transform_text(self, y: torch.Tensor) -> torch.Tensor:
        z = (y - self.text_mean.to(y.device)) @ self.text_projection.to(y.device)
        return F.normalize(z, dim=1) if self.normalize_output else z


def _center_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("a and b must be 2D tensors.")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"a and b must contain paired rows, got {a.shape[0]} and {b.shape[0]}.")
    if a.shape[0] < 2:
        raise ValueError("At least two paired samples are required.")

    a = a.detach().to(dtype=torch.float64, device="cpu")
    b = b.detach().to(dtype=torch.float64, device="cpu")
    a_mean = a.mean(dim=0, keepdim=True)
    b_mean = b.mean(dim=0, keepdim=True)
    return a - a_mean, b - b_mean, a_mean, b_mean


def procrustes_alignment(a: torch.Tensor, b: torch.Tensor, shared_dim: int | None = None) -> LinearTeacher:
    """Fit the generalized Orthogonal Procrustes teacher."""
    a_centered, b_centered, a_mean, b_mean = _center_pair(a, b)
    max_dim = min(a_centered.shape[1], b_centered.shape[1])
    dim = max_dim if shared_dim is None else min(shared_dim, max_dim)
    if dim <= 0:
        raise ValueError("shared_dim must be positive.")

    u, _, vh = torch.linalg.svd(a_centered.T @ b_centered, full_matrices=False)
    return LinearTeacher(a_mean, b_mean, u[:, :dim], vh.T[:, :dim])


def _inv_sqrt_psd(matrix: torch.Tensor, regularization: float) -> torch.Tensor:
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = torch.linalg.eigh(sym)
    eigvals = torch.clamp(eigvals, min=0.0) + regularization
    return (eigvecs / torch.sqrt(eigvals)) @ eigvecs.T


def cca_alignment(
    a: torch.Tensor,
    b: torch.Tensor,
    shared_dim: int | None = None,
    regularization: float = 0.1,
) -> LinearTeacher:
    """Fit a regularized CCA teacher."""
    if regularization <= 0:
        raise ValueError("regularization must be positive.")

    a_centered, b_centered, a_mean, b_mean = _center_pair(a, b)
    max_dim = min(a_centered.shape[0] - 1, a_centered.shape[1], b_centered.shape[1])
    dim = max_dim if shared_dim is None else min(shared_dim, max_dim)
    if dim <= 0:
        raise ValueError("shared_dim must be positive and no larger than the usable paired rank.")

    denominator = a_centered.shape[0] - 1
    sigma_xx = a_centered.T @ a_centered / denominator
    sigma_yy = b_centered.T @ b_centered / denominator
    sigma_xy = a_centered.T @ b_centered / denominator
    inv_x = _inv_sqrt_psd(sigma_xx, regularization)
    inv_y = _inv_sqrt_psd(sigma_yy, regularization)
    u, _, vh = torch.linalg.svd(inv_x @ sigma_xy @ inv_y, full_matrices=False)

    return LinearTeacher(
        a_mean,
        b_mean,
        inv_x @ u[:, :dim],
        inv_y @ vh.T[:, :dim],
    )
