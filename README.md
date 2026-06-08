# SOTAlign Reproduction

This repository is an unofficial PyTorch implementation of **SOTAlign: Semi-Supervised
Alignment of Unimodal Vision and Language Models via Optimal Transport**. 
The goal is to reproduce the method clearly enough that the training pipeline, 
design choices, and experimental results can be audited and reported.

SOTAlign aligns frozen pretrained image and text encoders. It first fits a
linear teacher on a limited set of paired image-text examples, then trains
learnable alignment layers using both paired data and unpaired unimodal data.
The semi-supervised signal is KLOT, an optimal-transport divergence that
matches the transport plan induced by the learned space to the transport plan
induced by the teacher space.

## Project Structure

```text
.
├── configs/                  # Training configurations
├── data/                     # Local datasets, manifests, and embeddings
├── examples/                 # Small synthetic sanity checks
├── results/                  # CSV/JSON experiment summaries
├── scripts/                  # Data, training, evaluation, and reproduction scripts
├── sotalign/                 # Core SOTAlign implementation
├── tests/                    # Unit tests for core math and utilities
└── README.md                 # Reproduction report and commands
```

## Where to Find Results

Current summarized results are stored under `results/`:

```text
results/
├── validation_qwen4b/
│   ├── validation_summary.csv
│   └── validation_summary.json
└── table1_qwen4b/
    └── table1_supported.csv
```

`results/validation_qwen4b/validation_summary.csv` contains the main validation
comparison between the CCA teacher and SOTAlign on held-out CC3M and fixed COCO.

`results/table1_qwen4b/table1_supported.csv` contains the currently completed
supported Table 1 rows for the CCA and Procrustes teachers.

## Method Summary

Let:

```text
A = paired image embeddings
B = paired text embeddings
X = unpaired image embeddings
Y = unpaired text embeddings
```

Rows of `A` and `B` are matched image-text pairs. Rows of `X` and `Y` are not
assumed to be paired.

SOTAlign has two stages:

1. **Linear teacher fitting.** A linear alignment model is fit on `(A, B)` only.
   This implementation supports CCA and Orthogonal Procrustes teachers.
2. **Semi-supervised alignment.** Trainable image/text projections `f` and `g`
   are initialized from the teacher and optimized with:

```text
loss = supervised_siglip_loss + alpha * regularization_loss
```

The supervised term is a SigLIP-style contrastive loss over paired mini-batches.
The regularization term compares unpaired image/text affinities in the learned
space against affinities in the teacher space. The default regularizer is KLOT.

## KLOT Mathematical Details

KLOT is the main optimal-transport component of SOTAlign. For a mini-batch of
unpaired image embeddings `X` and unpaired text embeddings `Y`, the learned
alignment layers produce normalized embeddings:

```text
z_x = f(X)
z_y = g(Y)
```

The student affinity matrix is:

```text
K = z_x z_y^T
```

The linear teacher produces a reference-space affinity matrix:

```text
K* = W_x(X) W_y(Y)^T
```

Instead of forcing the individual affinities in `K` to equal those in `K*`,
KLOT compares the **optimal transport plans** induced by the two matrices:

```text
P  = OT_epsilon(K)
P* = OT_epsilon*(K*)
KLOT(K, K*) = KL(P* || P)
```

The Sinkhorn solver uses uniform probability marginals, so each transport plan
has rows summing to `1 / n` and columns summing to `1 / m`. In this
implementation, `sotalign/ot.py` computes the Sinkhorn plans in log space for
numerical stability.

The key implementation detail is the gradient. A naive implementation would
backpropagate through every Sinkhorn iteration. SOTAlign avoids this by using
the explicit gradient derived in the paper:

```text
d KLOT / d K = (P - P*) / epsilon
```

The code implements this with a custom PyTorch autograd function. The forward
pass returns the true KL value:

```text
sum P* (log P* - log P)
```

but the backward pass injects the explicit gradient directly.

## Implementation Map

- `sotalign/alignment.py`: CCA and Orthogonal Procrustes teacher fitting.
- `sotalign/model.py`: trainable SOTAlign projections, supervised loss,
  regularization losses, optimizer loop, progress logging.
- `sotalign/ot.py`: Sinkhorn solver and KLOT divergence with the explicit
  backward gradient from the paper.
- `sotalign/encoders.py`: frozen Hugging Face image/text encoder wrappers.
- `sotalign/metrics.py`: paired and grouped retrieval Recall@k.
- `scripts/extract_embeddings.py`: extract frozen image/text embeddings.
- `scripts/build_embedding_bundle.py`: build `A/B/X/Y` training bundles.
- `scripts/train_sotalign.py`: train a SOTAlign checkpoint.
- `scripts/evaluate_retrieval.py`: evaluate a trained checkpoint.
- `scripts/evaluate_teacher_retrieval.py`: evaluate a closed-form teacher.
- `scripts/run_table1.py`, `scripts/run_table4.py`, `scripts/run_figure4.py`:
  reproduction runners.

## Implemented Scope

Implemented:

- CCA and Orthogonal Procrustes linear teachers.
- Trainable linear image/text alignment layers.
- SigLIP-style supervised objective.
- KLOT regularization with explicit-gradient autograd.
- CKA and generalized InfoNCE regularization baselines for Table 1.
- Lion optimizer and cosine learning-rate scheduling.
- CC3M and COCO manifest preparation.
- Hugging Face embedding extraction.
- Chunked and grouped retrieval evaluation.
- Reproduction runners for Table 4, Figure 4, and supported Table 1 ablations.

Not implemented:

- The paper's contrastive teacher column in Table 1. That requires a separate
  supervised teacher-training stage.

## Encoder Configuration

The paper-like default encoders are:

```text
Image encoder: facebook/dinov3-vitl16-pretrain-lvd1689m
Text encoder:  nvidia/NV-Embed-v2
```

For hardware-constrained experiments, this project also supports Qwen3
embedding models. Qwen3-Embedding models require last-token pooling with left
padding; `scripts/extract_embeddings.py` selects this automatically when the
model name contains `Qwen3-Embedding`.

The validated practical configuration used during development was:

```text
Image encoder: facebook/dinov3-vitl16-pretrain-lvd1689m
Text encoder:  Qwen/Qwen3-Embedding-4B
```

This is methodologically aligned with the paper's encoder-ablation setting, but
absolute numbers should not be interpreted as an exact NV-Embed-v2 reproduction.

## Hardware and Encoder Choice

The implementation was developed and evaluated on a single NVIDIA RTX 4090 GPU
with 24 GB of VRAM. This hardware is sufficient for the SOTAlign training stage
because only lightweight projection layers are trained, but it constrains
feature extraction with very large text encoders.

The paper primarily uses `nvidia/NV-Embed-v2` as the text encoder. In practice,
NV-Embed-v2 was memory intensive for the available 24 GB GPU during text
embedding extraction. Therefore, the main practical reproduction uses
`Qwen/Qwen3-Embedding-4B`. This keeps the experimental setting faithful to the
method, because the encoders remain frozen and SOTAlign still learns only the
cross-modal alignment layers. The paper also includes Qwen-family text encoders
in its encoder ablations, so Qwen3-Embedding-4B is a reasonable hardware-aware
substitute.

The consequence is that results should be interpreted as a **methodological
reproduction** rather than an exact numeric reproduction of the NV-Embed-v2
configuration. The main question is whether the qualitative behavior is
preserved: the linear teacher should provide a meaningful initial alignment, and
KLOT-based SOTAlign should improve that alignment using unpaired data.

## Environment

Create an isolated environment on the GPU machine:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[extract,download,dev]"
```

Create the expected directories:

```bash
mkdir -p data/raw data/manifests data/embeddings data/embeddings/bundles checkpoints results
```

For CUDA servers, install a PyTorch build compatible with the installed driver.

## Data Preparation

### CC3M

The original Google Cloud TSV endpoint may return 403. The script supports a
Hugging Face metadata fallback:

```bash
python scripts/prepare_cc3m.py \
  --output data/raw/cc3m \
  --source huggingface
```

Download images with `img2dataset`, then convert the downloaded files to a
manifest:

```bash
python scripts/manifest_from_img2dataset.py \
  --input data/raw/cc3m/images/train \
  --output data/manifests/cc3m_train_downloaded.jsonl \
  --split train
```

CC3M is URL-based, so some images will fail to download. The final usable row
count should be reported with the results.

### COCO

Download COCO 2014 images and annotations from the COCO website. The expected
layout is:

```text
data/raw/coco/
  annotations/captions_val2014.json
  val2014/
  train2014/
```

Build the validation manifest:

```bash
python scripts/prepare_coco.py \
  --coco-root data/raw/coco \
  --split val2014 \
  --output data/manifests/coco_val2014.jsonl
```

COCO has multiple captions per image. Use grouped evaluation for retrieval so
all captions with the same `image_id` are accepted as correct matches.

## Embedding Extraction

Extract CC3M embeddings with the paper-like encoders:

```bash
python scripts/extract_embeddings.py \
  --manifest data/manifests/cc3m_train_downloaded.jsonl \
  --image-encoder facebook/dinov3-vitl16-pretrain-lvd1689m \
  --text-encoder nvidia/NV-Embed-v2 \
  --output data/embeddings/cc3m_train.pt \
  --device cuda \
  --batch-size 64
```

Practical Qwen4B extraction:

```bash
python scripts/extract_embeddings.py \
  --manifest data/manifests/cc3m_train_downloaded.jsonl \
  --image-encoder facebook/dinov3-vitl16-pretrain-lvd1689m \
  --text-encoder Qwen/Qwen3-Embedding-4B \
  --output data/embeddings/cc3m_train_qwen4b.pt \
  --device cuda \
  --batch-size 64 \
  --text-batch-size 16 \
  --max-text-length 128 \
  --text-dtype float16 \
  --text-pooling auto
```

If image and text embeddings are extracted into separate files, merge them by
row id:

```bash
python scripts/merge_embedding_modalities.py \
  --image-source data/embeddings/cc3m_train.pt \
  --text-source data/embeddings/cc3m_train_qwen4b.pt \
  --output data/embeddings/cc3m_train_qwen4b_merged.pt
```

Extract COCO embeddings similarly. If a merged COCO file contains non-finite
image embeddings, re-extract only COCO images and merge them with the text
source:

```bash
python scripts/extract_embeddings.py \
  --manifest data/manifests/coco_val2014.jsonl \
  --image-encoder facebook/dinov3-vitl16-pretrain-lvd1689m \
  --output data/embeddings/coco_val2014_images_fixed.pt \
  --device cuda \
  --batch-size 256 \
  --image-dtype float32 \
  --no-resume
```

```bash
python scripts/merge_embedding_modalities.py \
  --image-source data/embeddings/coco_val2014_images_fixed.pt \
  --text-source data/embeddings/coco_val2014_qwen4b.pt \
  --output data/embeddings/coco_val2014_qwen4b_fixed.pt
```

Always verify embeddings before long experiments:

```bash
python - <<'PY'
import torch

for path in [
    "data/embeddings/cc3m_train_qwen4b_merged.pt",
    "data/embeddings/coco_val2014_qwen4b_fixed.pt",
]:
    print("\n" + path)
    p = torch.load(path, map_location="cpu")
    for key in ["image_embeddings", "text_embeddings"]:
        t = p[key]
        bad_rows = 0
        nan_count = 0
        inf_count = 0
        for start in range(0, t.shape[0], 10000):
            x = t[start:start + 10000].float()
            finite = torch.isfinite(x)
            bad_rows += int((~finite.all(dim=1)).sum())
            nan_count += int(torch.isnan(x).sum())
            inf_count += int(torch.isinf(x).sum())
        print(key, tuple(t.shape), t.dtype, "bad_rows=", bad_rows, "nan=", nan_count, "inf=", inf_count)
    if "image_ids" in p and "text_ids" in p:
        print("same_ids=", p["image_ids"] == p["text_ids"])
PY
```

## Training Bundle Format

The trainer consumes a `.pt` bundle:

```python
{
    "A": paired_image_embeddings,
    "B": paired_text_embeddings,
    "X": unpaired_image_embeddings,
    "Y": unpaired_text_embeddings,
}
```

Build a bundle from a paired embedding file:

```bash
python scripts/build_embedding_bundle.py \
  --paired data/embeddings/cc3m_train_qwen4b_merged.pt \
  --output data/embeddings/bundles/cc3m_qwen4b_100k_500k.pt \
  --num-pairs 100000 \
  --num-unpaired-images 500000 \
  --num-unpaired-texts 500000 \
  --exclude-paired-from-unpaired
```

`--exclude-paired-from-unpaired` removes the selected supervised pair IDs from
the unpaired pools when IDs are available.

## Model Configuration

Paper-like configuration:

```text
configs/paper_sotalign.json
```

24 GB GPU Qwen4B configuration:

```text
configs/qwen_sotalign.json
```

The main hyperparameters are:

```text
steps = 2000
learning_rate = 1e-4
weight_decay = 1e-5
optimizer = lion
cosine_schedule = true
shared_dim = 1024
klot_epsilon = 0.05
klot_target_epsilon = 0.005
sinkhorn_iterations = 100
alpha = 1e-4
```

This repository uses `epsilon_student=0.05` and `epsilon_teacher=0.005`. The
paper text states `0.05` in the joint embedding space and `0.01` in the
reference space. This difference should be reported when comparing exact
hyperparameter settings.

Training progress prints:

```text
loss = supervised + alpha * regularization
```

The `regularization` term is KLOT, CKA, or InfoNCE depending on the selected
`divergence`.

## Smoke Test

Run a small end-to-end experiment before long jobs:

```bash
python scripts/build_embedding_bundle.py \
  --paired data/embeddings/cc3m_train_qwen4b_merged.pt \
  --output data/embeddings/bundles/smoke.pt \
  --num-pairs 1000 \
  --num-unpaired-images 10000 \
  --num-unpaired-texts 10000 \
  --exclude-paired-from-unpaired
```

```bash
python scripts/train_sotalign.py \
  --embeddings data/embeddings/bundles/smoke.pt \
  --config configs/qwen_sotalign.json \
  --output checkpoints/smoke.pt
```

```bash
python scripts/evaluate_retrieval.py \
  --checkpoint checkpoints/smoke.pt \
  --embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --device cuda \
  --ks 1,5,10 \
  --chunk-size 512 \
  --grouped
```

## Main Validation Run

Train a Qwen4B SOTAlign checkpoint:

```bash
python scripts/train_sotalign.py \
  --embeddings data/embeddings/bundles/cc3m_qwen4b_100k_500k.pt \
  --config configs/qwen_sotalign.json \
  --output checkpoints/cc3m_qwen4b_100k_500k.pt
```

Evaluate SOTAlign on COCO:

```bash
python scripts/evaluate_retrieval.py \
  --checkpoint checkpoints/cc3m_qwen4b_100k_500k.pt \
  --embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --device cuda \
  --ks 1,5,10 \
  --chunk-size 512 \
  --grouped
```

Evaluate the CCA teacher baseline:

```bash
python scripts/evaluate_teacher_retrieval.py \
  --bundle data/embeddings/bundles/cc3m_qwen4b_100k_500k.pt \
  --embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --teacher cca \
  --shared-dim 1024 \
  --cca-regularization 0.001 \
  --ks 1,5,10 \
  --chunk-size 512 \
  --grouped
```

The development run showed the expected qualitative behavior: SOTAlign improved
over the CCA teacher on held-out CC3M and fixed COCO retrieval.

## Table 1 Ablation

Table 1 studies the teacher and regularization choices. This implementation
supports:

```text
Procrustes + None
Procrustes + CKA
Procrustes + InfoNCE
Procrustes + KLOT
CCA + None
CCA + CKA
CCA + InfoNCE
CCA + KLOT
```

Table 1 is the most direct reproduction target for the core methodological
claim of the paper. The central contribution of SOTAlign is not only that it
achieves strong retrieval performance, but that a linear teacher trained from a
limited paired dataset can be improved using KLOT regularization on unpaired
image and text data. Table 1 isolates this claim by comparing different
teachers and different regularizers.

In the paper, KLOT systematically outperforms CKA and InfoNCE, and the best
reported Table 1 row is obtained with a CCA teacher and KLOT regularization
(`30.3%` Mean R@1). This is why Table 1 is prioritized: it directly tests
whether the implementation reproduces the paper's main mechanism. Because this
repository uses a smaller Qwen3 text encoder and a time-dependent CC3M download,
the absolute numbers are not expected to exactly match the paper. The key
criterion is the qualitative pattern:

- CCA and Procrustes should provide non-random linear teacher baselines.
- KLOT should be competitive with or stronger than CKA and InfoNCE.
- CCA + KLOT should be among the strongest supported configurations.
- SOTAlign should improve over the corresponding linear teacher when unpaired
  data is useful.

Build the Table 1 bundle:

```bash
python scripts/build_embedding_bundle.py \
  --paired data/embeddings/cc3m_train_qwen4b_merged.pt \
  --output data/embeddings/bundles/cc3m_qwen4b_table1_10k_1m.pt \
  --num-pairs 10000 \
  --num-unpaired-images 1000000 \
  --num-unpaired-texts 1000000 \
  --exclude-paired-from-unpaired
```

Run all supported rows:

```bash
python scripts/run_table1.py \
  --bundle data/embeddings/bundles/cc3m_qwen4b_table1_10k_1m.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --base-config configs/qwen_sotalign.json \
  --output-dir results/table1_qwen4b \
  --device cuda \
  --chunk-size 512 \
  --grouped
```

Long runs can be split by column or row. Completed checkpoints and metric JSON
files are reused unless `--force` is passed.

Run one teacher column:

```bash
python scripts/run_table1.py \
  --bundle data/embeddings/bundles/cc3m_qwen4b_table1_10k_1m.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --base-config configs/qwen_sotalign.json \
  --output-dir results/table1_qwen4b \
  --teacher cca \
  --device cuda \
  --chunk-size 512 \
  --grouped
```

Run one row:

```bash
python scripts/run_table1.py \
  --bundle data/embeddings/bundles/cc3m_qwen4b_table1_10k_1m.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --base-config configs/qwen_sotalign.json \
  --output-dir results/table1_qwen4b \
  --teacher cca \
  --divergence klot \
  --device cuda \
  --chunk-size 512 \
  --grouped
```

Outputs:

```text
results/table1_qwen4b/configs/
results/table1_qwen4b/checkpoints/
results/table1_qwen4b/metrics/
results/table1_qwen4b/table1_supported.csv
```

## Figure 4 Scaling Study

Figure 4 studies how performance changes with paired and unpaired sample
counts.

Run the paired-data sweep:

```bash
python scripts/run_figure4.py \
  --cc3m-embeddings data/embeddings/cc3m_train_qwen4b_merged.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --config configs/qwen_sotalign.json \
  --output-dir results/figure4_qwen4b_paired \
  --device cuda \
  --chunk-size 512 \
  --grouped \
  --only paired
```

Run the unpaired-data sweep:

```bash
python scripts/run_figure4.py \
  --cc3m-embeddings data/embeddings/cc3m_train_qwen4b_merged.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --config configs/qwen_sotalign.json \
  --output-dir results/figure4_qwen4b_unpaired \
  --device cuda \
  --chunk-size 512 \
  --grouped \
  --only unpaired
```

Outputs:

```text
results/figure4_qwen4b_paired/figure4_results.csv
results/figure4_qwen4b_unpaired/figure4_results.csv
```

## Table 4 Retrieval Row

Run a Table 4-style SOTAlign COCO retrieval experiment:

```bash
python scripts/run_table4.py \
  --cc3m-embeddings data/embeddings/cc3m_train_qwen4b_merged.pt \
  --coco-embeddings data/embeddings/coco_val2014_qwen4b_fixed.pt \
  --config configs/qwen_sotalign.json \
  --output-dir results/table4_qwen4b \
  --device cuda \
  --chunk-size 512 \
  --grouped
```

Output:

```text
results/table4_qwen4b/table4_sotalign.csv
```

## Development Validation Results

Before running the full Table 1 sweep, the implementation was validated with a
larger Qwen4B training bundle containing 100k paired CC3M examples and 500k
unpaired images/texts. The fixed COCO embedding file was used for evaluation.
The result artifacts are stored in:

```text
results/validation_qwen4b/validation_summary.csv
results/validation_qwen4b/validation_summary.json
results/table1_qwen4b/table1_supported.csv
```

Held-out CC3M:

```text
CCA teacher mean R@1  = 0.1143
CCA teacher mean R@5  = 0.2528
CCA teacher mean R@10 = 0.3306

SOTAlign mean R@1     = 0.1392
SOTAlign mean R@5     = 0.2961
SOTAlign mean R@10    = 0.3807
```

COCO validation with grouped retrieval:

```text
CCA teacher mean R@1  = 0.0907
CCA teacher mean R@5  = 0.2079
CCA teacher mean R@10 = 0.2786

SOTAlign mean R@1     = 0.1081
SOTAlign mean R@5     = 0.2426
SOTAlign mean R@10    = 0.3232
```

These results support the expected behavior of the method: the CCA teacher
already gives a meaningful alignment, and SOTAlign improves it by using unpaired
data through the regularization objective.

### Table 1 Results

The completed supported Table 1 run contains the CCA and Procrustes teacher
columns. The script stores recall values as fractions.

| Teacher | Divergence | Mean R@1 | I2T R@1 | T2I R@1 |
|---|---:|---:|---:|---:|
| Procrustes | None | 0.0664 | 0.0844 | 0.0483 |
| Procrustes | CKA | 0.0471 | 0.0572 | 0.0369 |
| Procrustes | InfoNCE | 0.0470 | 0.0572 | 0.0369 |
| Procrustes | KLOT | 0.0471 | 0.0573 | 0.0370 |
| CCA | None | 0.0672 | 0.0852 | 0.0491 |
| CCA | CKA | 0.0647 | 0.0792 | 0.0502 |
| CCA | InfoNCE | 0.0647 | 0.0792 | 0.0502 |
| CCA | KLOT | 0.0647 | 0.0792 | 0.0502 |

The validation run and Table 1 show complementary behavior. In the larger
100k/500k validation setting, SOTAlign improves over the CCA teacher on both
held-out CC3M and COCO. In the smaller Table 1 setting, however, the linear
teacher baselines (`None`) are stronger than the semi-supervised regularized
rows for both CCA and Procrustes. Among regularized rows, KLOT is marginally the
best for both teachers, but the differences between KLOT, CKA, and InfoNCE are
extremely small at the displayed precision.

This supported Table 1 result does not yet reproduce the paper's Table 1 trend,
where CCA + KLOT is the strongest row. The discrepancy should be discussed
alongside the successful validation result. Possible explanations include the
use of Qwen3-Embedding-4B instead of NV-Embed-v2, the smaller Table 1 bundle and 
the lack of hyperparameter tuning for `alpha`, KLOT epsilon values, and batch 
budgets under this encoder pair.

## Result Reporting

For each experiment, report:

- image encoder and text encoder;
- number of downloaded/usable CC3M rows;
- number of paired examples and unpaired examples in the bundle;
- teacher type and regularization type;
- training config path and changed hyperparameters;
- COCO evaluation protocol (`--grouped`, image deduplication enabled);
- Recall@1, Recall@5, and Recall@10 for image-to-text, text-to-image, and mean.

For Qwen4B experiments, state that the experiment is a methodological
reproduction using a smaller Qwen3 text encoder rather than an exact
NV-Embed-v2 numeric reproduction.

## Limitations

- CC3M URLs decay over time, so the usable image count may differ from the
  paper.
- Hugging Face model revisions may differ from the checkpoints used by the
  authors.
- The paper text states teacher/reference epsilon `0.01`; this repository
  currently uses `0.005` in the default configs.
- COCO contains multiple captions per image; grouped evaluation is required for
  a fair retrieval protocol.
- Table 1 does not include the contrastive-teacher column.

## References

[1] **SOTAlign: Semi-Supervised Alignment of Unimodal Vision and Language
Models via Optimal Transport.** arXiv:2602.23353.

[2] Cuturi, M. **Sinkhorn Distances: Lightspeed Computation of Optimal
Transport.** NeurIPS, 2013.

[3] Zhai, X. et al. **Sigmoid Loss for Language Image Pre-Training.** ICCV,
2023.

[4] `facebook/dinov3-vitl16-pretrain-lvd1689m`, DINOv3 image encoder used for
frozen image embeddings.

[5] `Qwen/Qwen3-Embedding-4B`, Qwen3 text embedding encoder used for the
hardware-aware reproduction.
