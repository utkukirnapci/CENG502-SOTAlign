"""Retrieval metrics for PyTorch aligned embeddings."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _encode_group_ids(
    image_group_ids: list[str],
    text_group_ids: list[str],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map shared image/text group labels to stable integer ids."""
    group_to_index: dict[str, int] = {}

    def encode(values: list[str]) -> list[int]:
        encoded: list[int] = []
        for value in values:
            key = str(value)
            if key not in group_to_index:
                group_to_index[key] = len(group_to_index)
            encoded.append(group_to_index[key])
        return encoded

    image_groups = torch.tensor(encode(image_group_ids), device=device)
    text_groups = torch.tensor(encode(text_group_ids), device=device)
    return image_groups, text_groups


def deduplicate_embeddings_by_group(
    embeddings: torch.Tensor,
    group_ids: list[str],
) -> tuple[torch.Tensor, list[str]]:
    """Keep the first embedding for each group id."""
    if embeddings.shape[0] != len(group_ids):
        raise ValueError("group_ids length must match embeddings.")
    seen: set[str] = set()
    indices: list[int] = []
    deduplicated_group_ids: list[str] = []
    for index, value in enumerate(group_ids):
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        indices.append(index)
        deduplicated_group_ids.append(key)
    index_tensor = torch.tensor(indices, device=embeddings.device)
    return embeddings[index_tensor], deduplicated_group_ids


def recall_at_k(affinity: torch.Tensor, *, k: int = 1, axis: int = 1) -> float:
    """Recall@k for paired rows/columns in an affinity matrix."""
    if affinity.ndim != 2 or affinity.shape[0] != affinity.shape[1]:
        raise ValueError(f"affinity must be square, got shape {tuple(affinity.shape)}.")
    if k <= 0:
        raise ValueError("k must be positive.")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1.")

    scores = affinity if axis == 1 else affinity.T
    k = min(k, scores.shape[1])
    topk = scores.topk(k, dim=1).indices
    targets = torch.arange(scores.shape[0], device=scores.device)[:, None]
    return float((topk == targets).any(dim=1).float().mean().detach().cpu())


def retrieval_recalls(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    chunk_size: int | None = None,
) -> dict[str, float]:
    """Compute image-to-text and text-to-image Recall@k."""
    if chunk_size is not None:
        return chunked_retrieval_recalls(image_embeddings, text_embeddings, ks=ks, chunk_size=chunk_size)
    affinity = F.normalize(image_embeddings, dim=1) @ F.normalize(text_embeddings, dim=1).T
    recalls: dict[str, float] = {}
    for k in ks:
        recalls[f"i2t_r@{k}"] = recall_at_k(affinity, k=k, axis=1)
        recalls[f"t2i_r@{k}"] = recall_at_k(affinity, k=k, axis=0)
    return recalls


def chunked_retrieval_recalls(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Memory-safe paired Recall@k without materializing all similarities."""
    if image_embeddings.shape[0] != text_embeddings.shape[0]:
        raise ValueError("Chunked paired retrieval expects equal numbers of image and text embeddings.")
    image_embeddings = F.normalize(image_embeddings, dim=1)
    text_embeddings = F.normalize(text_embeddings, dim=1)
    max_k = min(max(ks), image_embeddings.shape[0])
    targets = torch.arange(image_embeddings.shape[0], device=image_embeddings.device)

    i2t_hits = {k: 0 for k in ks}
    for start in range(0, image_embeddings.shape[0], chunk_size):
        end = min(start + chunk_size, image_embeddings.shape[0])
        scores = image_embeddings[start:end] @ text_embeddings.T
        topk = scores.topk(max_k, dim=1).indices
        target = targets[start:end, None]
        for k in ks:
            i2t_hits[k] += int((topk[:, :k] == target).any(dim=1).sum().detach().cpu())

    t2i_hits = {k: 0 for k in ks}
    for start in range(0, text_embeddings.shape[0], chunk_size):
        end = min(start + chunk_size, text_embeddings.shape[0])
        scores = text_embeddings[start:end] @ image_embeddings.T
        topk = scores.topk(max_k, dim=1).indices
        target = targets[start:end, None]
        for k in ks:
            t2i_hits[k] += int((topk[:, :k] == target).any(dim=1).sum().detach().cpu())

    total = image_embeddings.shape[0]
    recalls: dict[str, float] = {}
    for k in ks:
        recalls[f"i2t_r@{k}"] = i2t_hits[k] / total
        recalls[f"t2i_r@{k}"] = t2i_hits[k] / total
    return recalls


def grouped_retrieval_recalls(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    image_group_ids: list[str],
    text_group_ids: list[str],
    *,
    ks: tuple[int, ...] = (1, 5, 10),
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Memory-safe Recall@k where any item with the same group id is correct."""
    if image_embeddings.shape[0] != len(image_group_ids):
        raise ValueError("image_group_ids length must match image embeddings.")
    if text_embeddings.shape[0] != len(text_group_ids):
        raise ValueError("text_group_ids length must match text embeddings.")

    device = image_embeddings.device
    image_embeddings = F.normalize(image_embeddings, dim=1)
    text_embeddings = F.normalize(text_embeddings, dim=1)
    max_k = min(max(ks), max(image_embeddings.shape[0], text_embeddings.shape[0]))
    image_groups, text_groups = _encode_group_ids(image_group_ids, text_group_ids, device=device)

    i2t_hits = {k: 0 for k in ks}
    for start in range(0, image_embeddings.shape[0], chunk_size):
        end = min(start + chunk_size, image_embeddings.shape[0])
        scores = image_embeddings[start:end] @ text_embeddings.T
        topk = scores.topk(min(max_k, text_embeddings.shape[0]), dim=1).indices
        target_groups = image_groups[start:end, None]
        retrieved_groups = text_groups[topk]
        for k in ks:
            i2t_hits[k] += int((retrieved_groups[:, :k] == target_groups).any(dim=1).sum().detach().cpu())

    t2i_hits = {k: 0 for k in ks}
    for start in range(0, text_embeddings.shape[0], chunk_size):
        end = min(start + chunk_size, text_embeddings.shape[0])
        scores = text_embeddings[start:end] @ image_embeddings.T
        topk = scores.topk(min(max_k, image_embeddings.shape[0]), dim=1).indices
        target_groups = text_groups[start:end, None]
        retrieved_groups = image_groups[topk]
        for k in ks:
            t2i_hits[k] += int((retrieved_groups[:, :k] == target_groups).any(dim=1).sum().detach().cpu())

    recalls: dict[str, float] = {}
    for k in ks:
        recalls[f"i2t_r@{k}"] = i2t_hits[k] / image_embeddings.shape[0]
        recalls[f"t2i_r@{k}"] = t2i_hits[k] / text_embeddings.shape[0]
    return recalls
