"""SOTAlign model for precomputed PyTorch embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import torch
from torch import nn
import torch.nn.functional as F

from .alignment import LinearTeacher, cca_alignment, procrustes_alignment
from .ot import klot_divergence
from .optim import Lion


@dataclass(frozen=True)
class SOTAlignConfig:
    teacher: str = "cca"
    steps: int = 2000
    batch_size: int = 512
    paired_batch_size: int | None = None
    unpaired_batch_size: int | None = None
    embedding_device: str = "model"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    optimizer: str = "lion"
    cosine_schedule: bool = True
    divergence: str = "klot"
    alpha: float = 1e-4
    klot_epsilon: float = 0.05
    klot_target_epsilon: float = 0.005
    infonce_temperature: float = 1.0
    infonce_target_temperature: float = 0.01
    sinkhorn_iterations: int = 100
    cca_regularization: float = 0.1
    device: str = "auto"
    log_every: int = 100
    progress_every: int = 0
    seed: int = 0


@dataclass
class TrainingHistory:
    total_loss: list[float] = field(default_factory=list)
    supervised_loss: list[float] = field(default_factory=list)
    klot_loss: list[float] = field(default_factory=list)


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SOTAligner(nn.Module):
    """SOTAlign module for precomputed frozen image/text embeddings."""

    def __init__(
        self,
        *,
        image_dim: int,
        text_dim: int,
        shared_dim: int,
        config: SOTAlignConfig | None = None,
    ) -> None:
        super().__init__()
        if image_dim <= 0 or text_dim <= 0 or shared_dim <= 0:
            raise ValueError("image_dim, text_dim, and shared_dim must be positive.")

        self.image_dim = image_dim
        self.text_dim = text_dim
        self.shared_dim = shared_dim
        self.config = config or SOTAlignConfig()
        self.device_ = choose_device(self.config.device)

        self.image_projection = nn.Linear(image_dim, shared_dim, bias=False)
        self.text_projection = nn.Linear(text_dim, shared_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(20.0))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))
        self.teacher_: LinearTeacher | None = None
        self.to(self.device_)

    @torch.no_grad()
    def fit_teacher(self, a: torch.Tensor, b: torch.Tensor) -> LinearTeacher:
        if self.config.teacher == "cca":
            teacher = cca_alignment(a, b, shared_dim=self.shared_dim, regularization=self.config.cca_regularization)
        elif self.config.teacher == "procrustes":
            teacher = procrustes_alignment(a, b, shared_dim=self.shared_dim)
        else:
            raise ValueError("config.teacher must be either 'cca' or 'procrustes'.")

        image_teacher_weight = teacher.image_projection.T.to(self.device_, dtype=self.image_projection.weight.dtype)
        text_teacher_weight = teacher.text_projection.T.to(self.device_, dtype=self.text_projection.weight.dtype)
        image_rows = min(self.image_projection.weight.shape[0], image_teacher_weight.shape[0])
        text_rows = min(self.text_projection.weight.shape[0], text_teacher_weight.shape[0])
        self.image_projection.weight[:image_rows].copy_(image_teacher_weight[:image_rows])
        self.text_projection.weight[:text_rows].copy_(text_teacher_weight[:text_rows])
        self.teacher_ = teacher.to(self.device_)
        return self.teacher_

    def fit_embeddings(self, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> TrainingHistory:
        """Fit SOTAlign on paired `(a, b)` and unpaired `(x, y)` embeddings."""
        a = self._as_embedding_tensor(a, "a")
        b = self._as_embedding_tensor(b, "b")
        x = self._as_embedding_tensor(x, "x")
        y = self._as_embedding_tensor(y, "y")
        self._validate_shapes(a, b, x, y)
        torch.manual_seed(self.config.seed)
        teacher = self.fit_teacher(a, b)

        optimizer = self._build_optimizer()
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.steps)
            if self.config.cosine_schedule
            else None
        )
        history = TrainingHistory()
        paired_batch = self._paired_batch_size(a.shape[0])
        unpaired_batch = self._unpaired_batch_size(x.shape[0], y.shape[0], paired_batch)

        started_at = time.perf_counter()
        last_progress_at = started_at

        for step in range(1, self.config.steps + 1):
            step_started_at = time.perf_counter()
            paired_idx = torch.randint(a.shape[0], (paired_batch,), device=a.device)
            image_idx = torch.randint(x.shape[0], (unpaired_batch,), device=x.device)
            text_idx = torch.randint(y.shape[0], (unpaired_batch,), device=y.device)

            optimizer.zero_grad(set_to_none=True)
            total_loss, supervised_loss, klot_loss = self.loss(
                self._select_batch(a, paired_idx),
                self._select_batch(b, paired_idx),
                self._select_batch(x, image_idx),
                self._select_batch(y, text_idx),
                teacher,
            )
            total_loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            with torch.no_grad():
                self.logit_scale.clamp_(min=1e-3)

            if step == 1 or step == self.config.steps or step % self.config.log_every == 0:
                history.total_loss.append(float(total_loss.detach().cpu()))
                history.supervised_loss.append(float(supervised_loss.detach().cpu()))
                history.klot_loss.append(float(klot_loss.detach().cpu()))
            if self._should_report_progress(step):
                if self.device_.type == "cuda":
                    torch.cuda.synchronize(self.device_)
                now = time.perf_counter()
                step_seconds = now - step_started_at
                average_seconds = (now - started_at) / step
                eta_seconds = average_seconds * (self.config.steps - step)
                print(
                    f"step {step}/{self.config.steps} "
                    f"loss={float(total_loss.detach().cpu()):.6f} "
                    f"supervised={float(supervised_loss.detach().cpu()):.6f} "
                    f"klot={float(klot_loss.detach().cpu()):.6f} "
                    f"step_time={step_seconds:.2f}s "
                    f"avg_step={average_seconds:.2f}s "
                    f"eta={_format_duration(eta_seconds)} "
                    f"elapsed={_format_duration(now - started_at)}",
                    flush=True,
                )
                last_progress_at = now

        return history

    def loss(
        self,
        a_batch: torch.Tensor,
        b_batch: torch.Tensor,
        x_batch: torch.Tensor,
        y_batch: torch.Tensor,
        teacher: LinearTeacher | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        teacher = teacher or self.teacher_
        if teacher is None:
            raise RuntimeError("Call fit_teacher or fit_embeddings before computing SOTAlign loss.")

        paired_affinity = self.encode_image(a_batch) @ self.encode_text(b_batch).T
        supervised_loss = self._siglip_loss(paired_affinity)

        unpaired_affinity = self.encode_image(x_batch) @ self.encode_text(y_batch).T
        with torch.no_grad():
            target_affinity = teacher.transform_image(x_batch) @ teacher.transform_text(y_batch).T
        klot_loss = self._regularization_loss(unpaired_affinity, target_affinity)

        total_loss = supervised_loss + self.config.alpha * klot_loss
        return total_loss, supervised_loss, klot_loss

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        x = self._as_tensor(x, "x")
        return F.normalize(self.image_projection(x), dim=1)

    def encode_text(self, y: torch.Tensor) -> torch.Tensor:
        y = self._as_tensor(y, "y")
        return F.normalize(self.text_projection(y), dim=1)

    def _siglip_loss(self, affinity: torch.Tensor) -> torch.Tensor:
        labels = -torch.ones_like(affinity)
        labels.fill_diagonal_(1.0)
        logits = self.logit_scale * affinity + self.logit_bias
        return F.softplus(-labels * logits).sum() / affinity.shape[0]

    def _regularization_loss(self, affinity: torch.Tensor, target_affinity: torch.Tensor) -> torch.Tensor:
        if self.config.divergence == "none" or self.config.alpha == 0:
            return affinity.new_tensor(0.0)
        if self.config.divergence == "klot":
            return klot_divergence(
                affinity,
                target_affinity,
                epsilon=self.config.klot_epsilon,
                target_epsilon=self.config.klot_target_epsilon,
                iterations=self.config.sinkhorn_iterations,
            )
        if self.config.divergence == "infonce":
            target_probs = torch.softmax(target_affinity / self.config.infonce_target_temperature, dim=1)
            log_probs = torch.log_softmax(affinity / self.config.infonce_temperature, dim=1)
            return -(target_probs * log_probs).sum(dim=1).mean()
        if self.config.divergence == "cka":
            return 1.0 - _centered_kernel_alignment(affinity, target_affinity)
        raise ValueError("config.divergence must be one of: none, klot, infonce, cka.")

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self.config.optimizer == "lion":
            return Lion(self.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        if self.config.optimizer == "adamw":
            return torch.optim.AdamW(self.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        raise ValueError("config.optimizer must be either 'lion' or 'adamw'.")

    def _paired_batch_size(self, num_pairs: int) -> int:
        limit = self.config.batch_size if self.config.paired_batch_size is None else self.config.paired_batch_size
        return min(num_pairs, self.config.batch_size, limit)

    def _unpaired_batch_size(self, num_images: int, num_texts: int, paired_batch: int) -> int:
        if self.config.unpaired_batch_size is None:
            if self.config.paired_batch_size is None:
                limit = self.config.batch_size
            else:
                limit = max(1, self.config.batch_size - paired_batch)
        else:
            limit = self.config.unpaired_batch_size
        return min(num_images, num_texts, limit)

    def _should_report_progress(self, step: int) -> bool:
        progress_every = self.config.progress_every or self.config.log_every
        if progress_every <= 0:
            return False
        return step == 1 or step == self.config.steps or step % progress_every == 0

    def _as_embedding_tensor(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        if value.ndim != 2:
            raise ValueError(f"{name} must be a 2D tensor, got shape {tuple(value.shape)}.")
        if self.config.embedding_device == "model":
            device = self.device_
        elif self.config.embedding_device == "cpu":
            device = torch.device("cpu")
        else:
            raise ValueError("config.embedding_device must be either 'model' or 'cpu'.")
        return value.to(device=device, dtype=torch.float32)

    def _select_batch(self, tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return tensor[indices].to(
            device=self.device_,
            dtype=torch.float32,
            non_blocking=tensor.device.type == "cpu",
        )

    def _as_tensor(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        if value.ndim != 2:
            raise ValueError(f"{name} must be a 2D tensor, got shape {tuple(value.shape)}.")
        return value.to(device=self.device_, dtype=torch.float32)

    def _validate_shapes(self, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
        if a.shape[0] != b.shape[0]:
            raise ValueError("a and b must contain paired rows.")
        if a.shape[1] != self.image_dim or x.shape[1] != self.image_dim:
            raise ValueError("a and x must match image_dim.")
        if b.shape[1] != self.text_dim or y.shape[1] != self.text_dim:
            raise ValueError("b and y must match text_dim.")


def _centered_kernel_alignment(first: torch.Tensor, second: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    first_centered = first - first.mean(dim=0, keepdim=True) - first.mean(dim=1, keepdim=True) + first.mean()
    second_centered = second - second.mean(dim=0, keepdim=True) - second.mean(dim=1, keepdim=True) + second.mean()
    numerator = torch.sum(first_centered * second_centered)
    denominator = torch.linalg.vector_norm(first_centered) * torch.linalg.vector_norm(second_centered)
    return numerator / denominator.clamp_min(eps)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"
