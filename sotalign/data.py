"""Data loading helpers for SOTAlign embedding tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class EmbeddingBundle:
    """Paired and unpaired frozen embeddings used for SOTAlign training."""

    paired_images: torch.Tensor
    paired_texts: torch.Tensor
    unpaired_images: torch.Tensor
    unpaired_texts: torch.Tensor


def _first_present(mapping: dict, names: tuple[str, ...]) -> torch.Tensor:
    for name in names:
        if name in mapping:
            value = mapping[name]
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            return value
    raise KeyError(f"Missing tensor. Expected one of: {', '.join(names)}")


def load_embedding_bundle(path: str | Path, *, map_location: str | torch.device = "cpu") -> EmbeddingBundle:
    """Load training embeddings from a `.pt` file.

    Accepted key aliases:
    - paired image embeddings: `paired_images`, `A`
    - paired text embeddings: `paired_texts`, `B`
    - unpaired image embeddings: `unpaired_images`, `X`
    - unpaired text embeddings: `unpaired_texts`, `Y`
    """
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise TypeError("Embedding bundle must be a dictionary saved with torch.save.")

    return EmbeddingBundle(
        paired_images=_first_present(payload, ("paired_images", "A")),
        paired_texts=_first_present(payload, ("paired_texts", "B")),
        unpaired_images=_first_present(payload, ("unpaired_images", "X")),
        unpaired_texts=_first_present(payload, ("unpaired_texts", "Y")),
    )


def load_retrieval_embeddings(path: str | Path, *, map_location: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Load paired retrieval embeddings from a `.pt` file.

    Accepted key aliases:
    - images: `images`, `image_embeddings`, `A`
    - texts: `texts`, `text_embeddings`, `B`
    """
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise TypeError("Retrieval embeddings must be a dictionary saved with torch.save.")
    images = _first_present(payload, ("images", "image_embeddings", "A"))
    texts = _first_present(payload, ("texts", "text_embeddings", "B"))
    return images, texts


def load_retrieval_payload(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict:
    payload = torch.load(Path(path), map_location=map_location)
    if not isinstance(payload, dict):
        raise TypeError("Retrieval embeddings must be a dictionary saved with torch.save.")
    return payload
