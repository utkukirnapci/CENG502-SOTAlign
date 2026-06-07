"""Run the paired/unpaired scaling sweeps for Figure 4."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiment_utils import load_json, python_command, run, write_csv


PAIRED_SWEEP = (100, 1000, 5000, 10000, 50000, 100000)
UNPAIRED_SWEEP = (10000, 50000, 100000, 500000, 1000000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc3m-embeddings", required=True)
    parser.add_argument("--coco-embeddings", required=True)
    parser.add_argument("--config", default="configs/paper_sotalign.json")
    parser.add_argument("--output-dir", default="results/figure4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", choices=("paired", "unpaired", "both"), default="both")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--grouped", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def run_one(args: argparse.Namespace, label: str, pairs: int, unpaired: int) -> dict:
    out = Path(args.output_dir)
    bundle = out / "bundles" / f"{label}_p{pairs}_u{unpaired}.pt"
    checkpoint = out / "checkpoints" / f"{label}_p{pairs}_u{unpaired}.pt"
    metrics_json = out / "metrics" / f"{label}_p{pairs}_u{unpaired}.json"
    run(
        python_command(
            "scripts/build_embedding_bundle.py",
            "--paired",
            args.cc3m_embeddings,
            "--output",
            str(bundle),
            "--num-pairs",
            str(pairs),
            "--num-unpaired-images",
            str(unpaired),
            "--num-unpaired-texts",
            str(unpaired),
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
            "1",
            "--chunk-size",
            str(args.chunk_size),
            "--output-json",
            str(metrics_json),
            *(("--grouped",) if args.grouped else ()),
        )
    )
    metrics = load_json(metrics_json)
    return {
        "sweep": label,
        "pairs": pairs,
        "unpaired": unpaired,
        "i2t_r@1": metrics["i2t_r@1"],
        "t2i_r@1": metrics["t2i_r@1"],
        "mean_r@1": metrics["mean_r@1"],
    }


def main() -> None:
    args = parse_args()
    rows: list[dict] = []
    if args.only in ("paired", "both"):
        for pairs in PAIRED_SWEEP:
            rows.append(run_one(args, "paired_sweep", pairs, 1000000))
    if args.only in ("unpaired", "both"):
        for unpaired in UNPAIRED_SWEEP:
            rows.append(run_one(args, "unpaired_sweep", 10000, unpaired))
    write_csv(Path(args.output_dir) / "figure4_results.csv", rows)


if __name__ == "__main__":
    main()
