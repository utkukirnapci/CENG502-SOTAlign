"""PyTorch implementation of SOTAlign."""

from .alignment import LinearTeacher, cca_alignment, procrustes_alignment
from .metrics import deduplicate_embeddings_by_group, grouped_retrieval_recalls, recall_at_k, retrieval_recalls
from .model import SOTAlignConfig, SOTAligner, TrainingHistory
from .ot import klot_divergence, sinkhorn_plan

__all__ = [
    "LinearTeacher",
    "SOTAlignConfig",
    "SOTAligner",
    "TrainingHistory",
    "cca_alignment",
    "deduplicate_embeddings_by_group",
    "grouped_retrieval_recalls",
    "klot_divergence",
    "procrustes_alignment",
    "recall_at_k",
    "retrieval_recalls",
    "sinkhorn_plan",
]
