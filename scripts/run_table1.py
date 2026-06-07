"""Run supported Table 1 teacher/divergence ablations.

This covers Procrustes and CCA teachers with None, CKA, InfoNCE, and KLOT.
The paper's Contrastive teacher column is not included because it requires a
separate supervised teacher-training stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experiment_utils import load_json, python_command, run, write_config, write_csv


TEACHERS = ("procrustes", "cca")
DIVERGENCES = ("none", "cka", "infonce", "klot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="Training bundle, usually 10k pairs and 1M unpaired samples.")
    parser.add_argument("--coco-embeddings", required=True)
    parser.add_argument("--base-config", default="configs/paper_sotalign.json")
    parser.add_argument("--output-dir", default="results/table1")
    parser.add_argument("--teacher", choices=("all", *TEACHERS), default="all", help="Run one teacher column or all teachers.")
    parser.add_argument(
        "--divergence",
        choices=("all", *DIVERGENCES),
        default="all",
        help="Run one divergence row or all supported divergences.",
    )
    parser.add_argument("--force", action="store_true", help="Re-run training/evaluation even when outputs already exist.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shared-dim", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--grouped", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def selected_teachers(args: argparse.Namespace) -> tuple[str, ...]:
    if args.teacher == "all":
        return TEACHERS
    return (args.teacher,)


def selected_divergences(args: argparse.Namespace) -> tuple[str, ...]:
    if args.divergence == "all":
        return DIVERGENCES
    return (args.divergence,)


def row_from_metrics(metrics_json: Path, teacher: str, divergence: str) -> dict:
    metrics = load_json(metrics_json)
    return {
        "teacher": teacher,
        "divergence": divergence,
        "mean_r@1": metrics["mean_r@1"],
        "i2t_r@1": metrics["i2t_r@1"],
        "t2i_r@1": metrics["t2i_r@1"],
    }


def completed_rows(output_dir: str | Path) -> list[dict]:
    out = Path(output_dir)
    rows: list[dict] = []
    for teacher in TEACHERS:
        for divergence in DIVERGENCES:
            metrics_json = out / "metrics" / f"{teacher}_{divergence}.json"
            if metrics_json.exists():
                rows.append(row_from_metrics(metrics_json, teacher, divergence))
    return rows


def evaluate_teacher(args: argparse.Namespace, teacher: str) -> dict:
    out = Path(args.output_dir)
    metrics_json = out / "metrics" / f"{teacher}_none.json"
    if metrics_json.exists() and not args.force:
        print(f"reusing metrics: {metrics_json}", flush=True)
    else:
        run(
            python_command(
                "scripts/evaluate_teacher_retrieval.py",
                "--bundle",
                args.bundle,
                "--embeddings",
                args.coco_embeddings,
                "--teacher",
                teacher,
                "--shared-dim",
                str(args.shared_dim),
                "--ks",
                "1",
                "--chunk-size",
                str(args.chunk_size),
                "--output-json",
                str(metrics_json),
                *(("--grouped",) if args.grouped else ()),
            )
        )
    return row_from_metrics(metrics_json, teacher, "none")


def train_and_evaluate(args: argparse.Namespace, teacher: str, divergence: str) -> dict:
    out = Path(args.output_dir)
    config_path = out / "configs" / f"{teacher}_{divergence}.json"
    checkpoint = out / "checkpoints" / f"{teacher}_{divergence}.pt"
    metrics_json = out / "metrics" / f"{teacher}_{divergence}.json"
    write_config(args.base_config, config_path, {"teacher": teacher, "divergence": divergence, "device": args.device})
    if checkpoint.exists() and not args.force:
        print(f"reusing checkpoint: {checkpoint}", flush=True)
    else:
        run(python_command("scripts/train_sotalign.py", "--embeddings", args.bundle, "--config", str(config_path), "--output", str(checkpoint)))

    if metrics_json.exists() and not args.force:
        print(f"reusing metrics: {metrics_json}", flush=True)
    else:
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
    return row_from_metrics(metrics_json, teacher, divergence)


def main() -> None:
    args = parse_args()
    for teacher in selected_teachers(args):
        for divergence in selected_divergences(args):
            if divergence == "none":
                evaluate_teacher(args, teacher)
            else:
                train_and_evaluate(args, teacher, divergence)
    rows = completed_rows(args.output_dir)
    write_csv(Path(args.output_dir) / "table1_supported.csv", rows)
    print(f"wrote {len(rows)} completed rows to {Path(args.output_dir) / 'table1_supported.csv'}", flush=True)


if __name__ == "__main__":
    main()
