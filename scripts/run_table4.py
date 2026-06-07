"""Reproduce the SOTAlign row of Table 4 on COCO retrieval."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiment_utils import load_json, python_command, run, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc3m-embeddings", required=True)
    parser.add_argument("--coco-embeddings", required=True)
    parser.add_argument("--config", default="configs/paper_sotalign.json")
    parser.add_argument("--output-dir", default="results/table4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--grouped", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    bundle = out / "table4_sotalign_bundle.pt"
    checkpoint = out / "table4_sotalign.pt"
    metrics_json = out / "table4_sotalign_metrics.json"

    run(
        python_command(
            "scripts/build_embedding_bundle.py",
            "--paired",
            args.cc3m_embeddings,
            "--output",
            str(bundle),
            "--num-pairs",
            "10000",
            "--num-unpaired-images",
            "1000000",
            "--num-unpaired-texts",
            "1000000",
        )
    )
    run(python_command("scripts/train_sotalign.py", "--embeddings", str(bundle), "--config", args.config, "--output", str(checkpoint)))
    run(
        python_command(
            "scripts/evaluate_retrieval.py",
            "--checkpoint",
            str(checkpoint),
            "--embeddings",
            args.coco_embeddings,
            "--device",
            args.device,
            "--ks",
            "1,5",
            "--chunk-size",
            str(args.chunk_size),
            "--output-json",
            str(metrics_json),
            *(("--grouped",) if args.grouped else ()),
        )
    )

    metrics = load_json(metrics_json)
    write_csv(
        out / "table4_sotalign.csv",
        [
            {
                "method": "SOTAlign",
                "pairs": 10000,
                "unpaired_images": 1000000,
                "unpaired_texts": 1000000,
                "coco_i2t_r@1": metrics["i2t_r@1"],
                "coco_t2i_r@1": metrics["t2i_r@1"],
                "coco_mean_r@1": metrics["mean_r@1"],
            }
        ],
    )


if __name__ == "__main__":
    main()
