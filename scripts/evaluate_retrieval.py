"""Evaluate a trained SOTAlign checkpoint on paired retrieval embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign import SOTAlignConfig, SOTAligner, retrieval_recalls
from sotalign.data import load_retrieval_payload
from sotalign.metrics import deduplicate_embeddings_by_group, grouped_retrieval_recalls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint produced by train_sotalign.py.")
    parser.add_argument("--embeddings", required=True, help="Path to paired retrieval embeddings .pt file.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps.")
    parser.add_argument("--ks", default="1,5,10", help="Comma-separated recall cutoffs.")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Similarity chunk size for memory-safe evaluation.")
    parser.add_argument("--grouped", action="store_true", help="Treat rows with the same image_id/group_id as matching.")
    parser.add_argument(
        "--deduplicate-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For grouped evaluation, keep one image candidate/query per group id.",
    )
    parser.add_argument("--output-json", help="Optional path to save metrics as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(Path(args.checkpoint), map_location="cpu")
    config = dict(checkpoint["config"])
    config["device"] = args.device
    model = SOTAligner(
        image_dim=int(checkpoint["image_dim"]),
        text_dim=int(checkpoint["text_dim"]),
        shared_dim=int(checkpoint["shared_dim"]),
        config=SOTAlignConfig(**config),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    payload = load_retrieval_payload(args.embeddings)
    images = payload.get("image_embeddings", payload.get("images", payload.get("A")))
    texts = payload.get("text_embeddings", payload.get("texts", payload.get("B")))
    if images is None or texts is None:
        raise KeyError("Retrieval payload must contain image and text embeddings.")
    ks = tuple(int(item) for item in args.ks.split(",") if item)
    image_group_ids = None
    text_group_ids = None
    if args.grouped:
        image_group_ids = payload.get("image_group_ids", payload.get("group_ids"))
        text_group_ids = payload.get("text_group_ids", payload.get("group_ids"))
        if image_group_ids is None or text_group_ids is None:
            raise KeyError("Grouped evaluation requires group_ids/image_group_ids/text_group_ids in the embedding file.")
        image_group_ids = list(image_group_ids)
        text_group_ids = list(text_group_ids)
        if args.deduplicate_images:
            images, image_group_ids = deduplicate_embeddings_by_group(images, image_group_ids)

    with torch.no_grad():
        image_z = model.encode_image(images)
        text_z = model.encode_text(texts)
        if args.grouped:
            recalls = grouped_retrieval_recalls(
                image_z,
                text_z,
                image_group_ids,
                text_group_ids,
                ks=ks,
                chunk_size=args.chunk_size,
            )
        else:
            recalls = retrieval_recalls(image_z, text_z, ks=ks, chunk_size=args.chunk_size)

    for k in ks:
        recalls[f"mean_r@{k}"] = (recalls[f"i2t_r@{k}"] + recalls[f"t2i_r@{k}"]) / 2
    for name, value in recalls.items():
        print(f"{name}: {value:.4f}")
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(recalls, handle, indent=2)


if __name__ == "__main__":
    main()
