"""Evaluate a closed-form linear teacher directly on retrieval embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign import cca_alignment, procrustes_alignment, retrieval_recalls
from sotalign.data import load_embedding_bundle, load_retrieval_payload
from sotalign.metrics import deduplicate_embeddings_by_group, grouped_retrieval_recalls


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="Training bundle containing A and B.")
    parser.add_argument("--embeddings", required=True, help="Paired retrieval embeddings.")
    parser.add_argument("--teacher", choices=("cca", "procrustes"), default="cca")
    parser.add_argument("--shared-dim", type=int, default=1024)
    parser.add_argument("--cca-regularization", type=float, default=0.1)
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--grouped", action="store_true", help="Treat rows with the same image_id/group_id as matching.")
    parser.add_argument(
        "--deduplicate-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For grouped evaluation, keep one image candidate/query per group id.",
    )
    parser.add_argument("--output-json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_embedding_bundle(args.bundle)
    if args.teacher == "cca":
        teacher = cca_alignment(bundle.paired_images, bundle.paired_texts, args.shared_dim, args.cca_regularization)
    else:
        teacher = procrustes_alignment(bundle.paired_images, bundle.paired_texts, args.shared_dim)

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
        image_z = teacher.transform_image(images.float())
        text_z = teacher.transform_text(texts.float())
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
