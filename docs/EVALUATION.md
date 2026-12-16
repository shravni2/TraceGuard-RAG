# Evaluation and reproducibility

TraceGuard evaluates whether reconstruction-based unusualness scores can prioritize cybersecurity incident evidence without degrading factual retrieval. Its experiments use historical records from WitFoo Precinct6. The application is a retrospective analyst aid, not an attack classifier.

## Data and model configuration

The prepared corpus contains 8,367 records. The VAE is trained on structured feature vectors rather than raw identities or incident labels. Its 32 features include field-presence indicators, normalized message length, cyclic observation time, and one-hot event categories. The category vocabulary is fitted only on training records.

| Partition | Records | Purpose |
|---|---:|---|
| Training | 5,078 | Learn features and model weights |
| Calibration | 967 | Determine reconstruction-error threshold |
| Held-out test | 1,077 | Evaluate unseen single-membership cases |
| Shared-case records | 1,245 | Exploratory scoring only |

Single-membership incident cases are kept disjoint across partitions. Shared-membership records are excluded from training, calibration and test. This split is case-based rather than chronological.

The VAE uses a 32-unit hidden layer in both encoder and decoder, a four-dimensional Gaussian latent space, tanh hidden activations and sigmoid outputs. Training uses Adam, 25 epochs, learning rate 0.003, batch size 64, seed 42, and a mean binary cross-entropy objective with 0.15-weighted mean KL divergence. The first and final training objectives are 0.32957 and 0.07568.

At scoring time, the decoder reconstructs the encoder mean; mean squared error is used as the unusualness score. The calibration threshold is the 95th percentile of calibration scores (0.009455 in the recorded run). This is not an independently validated decision threshold for malicious activity.

## E1 - Held-out reconstruction

| Model | Mean test MSE | Median test MSE | Flagged records |
|---|---:|---:|---:|
| Feature-mean baseline | 0.017027 | 0.008255 | 84 / 1,077 |
| PCA, four dimensions | 0.001045 | 0.000003 | 75 / 1,077 |
| VAE, four dimensions | 0.009199 | 0.008093 | 120 / 1,077 |

Each model uses its own calibration-derived threshold. Flag rate is not detection accuracy. PCA has lower reconstruction error than the VAE for these features; the VAE's training loss reduction does not establish attack classification performance.

## E2 - Generated feature distributions

The VAE produces continuous numerical profiles by sampling its four-dimensional latent prior. The following comparison uses 1,000 profiles per method and real held-out features as the target distribution.

| Metric | Training bootstrap | PCA Gaussian | VAE prior |
|---|---:|---:|---:|
| Category mass MAE | 0.000000 | 0.025699 | 0.005805 |
| Hour-circle MAE | 0.000000 | 0.477183 | 0.990952 |
| Feature mean MAE | 0.003956 | 0.018432 | 0.008365 |
| Feature std. MAE | 0.015502 | 0.029026 | 0.053407 |
| Covariance MAE | 0.000824 | 0.001545 | 0.001907 |
| Nearest training RMSE | 0.000300 | 0.066163 | 0.083228 |
| Near-duplicate rate | 52.6% | 0% | 0% |

The training bootstrap is a resampling reference; it is not a novel generative model. Lower moment and feature-constraint errors mean closer agreement with the target or constraint. Nearest-neighbor distance and near-duplicate rate are descriptive statistics against a sampled training reference, not privacy guarantees. VAE outputs are never treated as valid, complete security logs.

## E3 - Paired evidence retrieval

The integrated benchmark contains 60 VAE-held-out cases and 300 paired questions. Questions are generated from exact timestamps and recorded field values rather than human-authored forensic tasks. The five candidate conditions comprise 60 queries each:

- Clean: admissible evidence only.
- Cross-case: natural records from other cases added.
- Future: later-in-time distractors added.
- Missing: one expected record removed.
- Compound: distractors and missing evidence.

Four methods use identical candidate pools and a top-five evidence budget. The optional novelty-aware score combines 85% relevance percentile rank with 15% reconstruction-error percentile rank after the case and time filters.

| Method | Recall@5 | MRR | Slot / abstention accuracy | Flagged evidence share |
|---|---:|---:|---:|---:|
| Metadata BM25 | 100.00% | 1.0000 | 100% | 7.00% |
| Metadata BM25 + VAE | 100.00% | 1.0000 | 100% | 7.00% |
| TraceGuard hybrid | 97.33% | 0.8859 | 96% | 6.67% |
| TraceGuard hybrid + VAE | 98.00% | 0.9089 | 96% | 6.67% |

The four methods have zero case/time violations because they enforce the relevant constraints. Available-evidence recall uses the expected records still present in each candidate pool. Slot accuracy is a deterministic field-resolution metric, not language model answer accuracy.

Paired bootstrap intervals use 2,000 case-level resamples per condition (seed 42). The same 60 cases appear in each condition, so the 300 questions should not be treated as independent cases.

| TraceGuard + VAE vs TraceGuard | Recall change (pp) | 95% interval (pp) | MRR change | 95% interval |
|---|---:|---:|---:|---:|
| Clean | 0.00 | [0.00, 0.00] | +0.025 | [-0.0167, 0.0667] |
| Cross-case | 0.00 | [0.00, 0.00] | +0.025 | [-0.0167, 0.0667] |
| Future | 0.00 | [0.00, 0.00] | +0.025 | [-0.0167, 0.0667] |
| Missing | +1.67 | [0.00, 5.00] | +0.020 | [0.0000, 0.0483] |
| Compound | +1.67 | [0.00, 5.00] | +0.020 | [0.0000, 0.0483] |

All reported recall and MRR intervals contain zero. The ranking gains are therefore statistically inconclusive. Metadata BM25 remains the strongest factual baseline, and flag exposure does not increase with the VAE rank.

## E4 - Local generation pilot

Four held-out cases, five conditions, two methods, and Qwen2.5 3B Instruct produce 40 method-query outcomes. Each method has 12 answerable and eight missing-evidence questions.

| Metric | Metadata | Metadata + VAE |
|---|---:|---:|
| Citation precision (answerable) | 41.67% | 75.00% |
| Citation recall (answerable) | 41.67% | 75.00% |
| Strict literal slot coverage (answerable) | 0% | 0% |
| Correct abstention (missing/compound) | 100% | 100% |
| Runtime errors | 0 | 0 |

Strict literal coverage requires the requested field and value in a verified quote, and the value in the generated statement. The zero scores warrant closer inspection of answer generation; they do not independently establish semantic correctness or incorrectness. The pilot is too small to support broad answer-quality claims.

## Reproduction

Run from the repository root after preparing the dataset and training the VAE.

### Integrated experiments

```powershell
.\evaluate_integrated.bat
```

To include the 4-case local Qwen pilot, with at most 40 inference attempts and fewer calls when the coverage gate abstains:

```powershell
.\evaluate_answers.bat
```

From an activated virtual environment, the same experiments can be run using the CLI:

```bash
python -m scripts.evaluate_integrated --dense
python -m scripts.evaluate_integrated --dense --generate-cases 4
```

Without dense embedding support, omit `--dense` to compare the two metadata-based methods.

### Original retrieval benchmark

The original retrieval benchmark can be reproduced separately with:

```powershell
.\research.bat
```

It contains 240 held-out test questions across seven retrieval methods, with additional development queries. It uses a different question set and should not be compared directly with the integrated VAE-held-out results as a paired experiment.

### Tests

```bash
python -m pytest -q
```

Corpus-dependent tests require prepared real data.

### Output files

All outputs are local and excluded from source control:

| Output | Contents |
|---|---|
| `results/vae/manifest.json` | Feature vocabulary, training parameters, counts, threshold and hashes |
| `results/vae/training.csv` | Per-epoch objective, reconstruction and KL values |
| `results/integrated/manifest.json` | Corpus/weight/benchmark hashes and evaluation settings |
| `results/integrated/reconstruction.csv` | Reconstruction comparison |
| `results/integrated/generation_profiles.csv` | Generated-profile metrics |
| `results/integrated/retrieval_summary.csv` | Retrieval metrics |
| `results/integrated/paired_ci.csv` | Case-paired bootstrap intervals |
| `results/integrated/llm_summary.csv` | Optional generation pilot metrics |
| `results/integrated/share_summary.zip` | Aggregate summary files only |

Record the dataset revision, software versions, model version, and the generated manifests for reproducibility. Preparing a different corpus or retraining a different checkpoint may produce different results.

## Limitations

The historical case membership is retrospective, and the VAE is not trained chronologically. The dataset evaluation lacks independent analyst-verified malicious/benign ground truth. Automatically generated exact-field questions favor lexical retrieval. Literal citation checks do not establish semantic support. Generated profile quality is mixed, and synthetic profiles are never inserted into the RAG evidence index. Human evaluation and temporally separated data are needed before deployment claims.
