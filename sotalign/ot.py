"""Optimal-transport utilities for SOTAlign.

The KLOT autograd function intentionally does not backpropagate through
Sinkhorn iterations. Its backward pass uses the explicit gradient derived in
the paper, which is the main computational trick behind scalable KLOT.
"""

from __future__ import annotations

import torch


def sinkhorn_plan(
    affinity: torch.Tensor,
    epsilon: float,
    *,
    iterations: int = 100,
) -> torch.Tensor:
    """Compute the entropic OT plan induced by an affinity matrix.

    The returned plan has uniform probability marginals, so rows sum to
    ``1 / n`` and columns sum to ``1 / m``. This matches the KLOT reference
    implementation from the paper.
    """
    if affinity.ndim != 2:
        raise ValueError(f"affinity must be a 2D matrix, got shape {tuple(affinity.shape)}.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")

    n, m = affinity.shape
    log_kernel = affinity / epsilon
    log_a = -torch.log(affinity.new_tensor(float(n)))
    log_b = -torch.log(affinity.new_tensor(float(m)))
    log_u = torch.zeros(n, dtype=affinity.dtype, device=affinity.device)
    log_v = torch.zeros(m, dtype=affinity.dtype, device=affinity.device)

    for _ in range(iterations):
        log_u = log_a - torch.logsumexp(log_kernel + log_v[None, :], dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u[:, None], dim=0)

    log_u_extra = log_a - torch.logsumexp(log_kernel + log_v[None, :], dim=1)
    log_v_extra = log_b - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    log_u = 0.5 * (log_u + log_u_extra)
    log_v = 0.5 * (log_v + log_v_extra)

    return torch.exp(log_kernel + log_u[:, None] + log_v[None, :])


class _KLOTDivergence(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        affinity: torch.Tensor,
        target_affinity: torch.Tensor,
        epsilon: float,
        target_epsilon: float,
        iterations: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            plan = sinkhorn_plan(affinity, epsilon, iterations=iterations)
            target_plan = sinkhorn_plan(target_affinity, target_epsilon, iterations=iterations)
            tiny = torch.finfo(affinity.dtype).tiny
            loss = torch.sum(target_plan * (torch.log(target_plan.clamp_min(tiny)) - torch.log(plan.clamp_min(tiny))))
            grad_affinity = (plan - target_plan) / epsilon

        ctx.save_for_backward(grad_affinity)
        return loss.to(dtype=affinity.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:
        (grad_affinity,) = ctx.saved_tensors
        return grad_output * grad_affinity, None, None, None, None


def klot_divergence(
    affinity: torch.Tensor,
    target_affinity: torch.Tensor,
    *,
    epsilon: float = 0.05,
    target_epsilon: float = 0.005,
    iterations: int = 100,
) -> torch.Tensor:
    """KLOT divergence with the paper's explicit backward gradient."""
    if affinity.shape != target_affinity.shape:
        raise ValueError(
            f"affinity and target_affinity must have same shape, got {tuple(affinity.shape)} and {tuple(target_affinity.shape)}."
        )
    return _KLOTDivergence.apply(affinity, target_affinity, float(epsilon), float(target_epsilon), int(iterations))
