"""Train SOTAlign from precomputed embedding tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign import SOTAlignConfig, SOTAligner
from sotalign.data import load_embedding_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True, help="Path to a .pt embedding bundle.")
    parser.add_argument("--output", required=True, help="Path to write the checkpoint .pt file.")
    parser.add_argument("--config", help="Optional JSON config file.")
    parser.add_argument("--shared-dim", type=int, help="Override shared embedding dimension.")
    parser.add_argument("--device", help="Override device: auto, cpu, cuda, cuda:0, mps.")
    parser.add_argument("--progress-every", type=int, help="Print training progress every N steps; use 1 for every step.")
    return parser.parse_args()


def load_config(path: str | None) -> dict:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    config_dict = load_config(args.config)
    shared_dim = args.shared_dim or int(config_dict.pop("shared_dim", 1024))
    if args.device is not None:
        config_dict["device"] = args.device
    if args.progress_every is not None:
        config_dict["progress_every"] = args.progress_every

    config = SOTAlignConfig(**config_dict)
    bundle = load_embedding_bundle(args.embeddings)
    model = SOTAligner(
        image_dim=bundle.paired_images.shape[1],
        text_dim=bundle.paired_texts.shape[1],
        shared_dim=shared_dim,
        config=config,
    )
    history = model.fit_embeddings(
        bundle.paired_images,
        bundle.paired_texts,
        bundle.unpaired_images,
        bundle.unpaired_texts,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "image_dim": model.image_dim,
            "text_dim": model.text_dim,
            "shared_dim": model.shared_dim,
            "history": history.__dict__,
        },
        output,
    )
    print(f"saved checkpoint: {output}")
    print(f"final total loss: {history.total_loss[-1]:.6f}")


if __name__ == "__main__":
    main()
