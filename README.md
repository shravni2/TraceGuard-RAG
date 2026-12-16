# TraceGuard-RAG

**Local-first cybersecurity incident investigation using retrieval-augmented generation, VAE-assisted triage, and cited LLM responses.**

TraceGuard is an interactive investigation workbench for historical cybersecurity incident records. It combines case- and time-constrained retrieval, a custom generative model for unusual-pattern scoring, and local Qwen inference to help analysts examine evidence without sending investigation context to a cloud inference API.

[Live workflow](#application-preview) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Benchmarks](#evaluation)

| Real-world data | Integrated benchmark | Generative model | Local inference |
|:--|:--|:--|:--|
| **8,367** prepared incident records | **300** paired questions, **60** held-out cases | **32 → 4 → 32** NumPy VAE | **Qwen 2.5 3B** via Ollama |

## Application preview

### Investigation workbench

![TraceGuard investigation dashboard showing case selection, admissible evidence, and calibrated unusual-record scores](docs/screenshots/investigation.png)

Explore historical records with an organization, incident, and observation cutoff. Review unusualness scores and choose a retrieval strategy before asking a question.

### Evidence exploration and VAE generation

| Evidence timeline and ranked records | Generative feature exploration |
|:--|:--|
| ![Evidence explorer showing the incident timeline](docs/screenshots/evidence.png) | ![VAE panel showing generated numerical feature profiles](docs/screenshots/vae.png) |
| Inspect the original evidence and related entities. | Sample the learned latent space without contaminating the evidence index. |

### Evaluation dashboard

![TraceGuard evaluation dashboard showing VAE and retrieval performance](docs/screenshots/evaluation.png)

Compare reconstruction quality, evidence recall, ranking, abstention, and scope violations on held-out data.

## Engineering highlights

- **Implemented a VAE from scratch:** NumPy encoder, reparameterization, decoder, gradient calculations, and Adam optimization.
- **Built a constrained retrieval pipeline:** lexical search, BGE sentence embeddings, reciprocal rank fusion, evidence scope filtering, and optional anomaly reranking.
- **Separated model evidence from generated content:** synthetic profiles never enter the search index; source IDs and literal quotations are checked before displaying cited answers.
- **Ran paired comparative experiments:** held-out incident cases, strong baseline methods, and case-level bootstrap confidence intervals.

## Features

- **Case- and time-constrained retrieval:** scope evidence to an organization, incident, and recorded observation cutoff.
- **Multiple retrieval strategies:** BM25, BGE semantic embeddings, hybrid rank fusion, and optional VAE-assisted ranking.
- **Reconstruction-based triage:** review unusual records using calibrated VAE reconstruction errors.
- **Generative feature profiles:** sample the VAE latent distribution and visualize synthetic numerical profiles without adding them to the evidence corpus.
- **Local cited answers:** generate responses with Qwen through Ollama, validate literal quotations and record IDs, and abstain when required evidence is absent.
- **Interactive investigations:** inspect evidence timelines, entity relationships, retrieval rankings, and evaluation metrics; export investigations as JSON or Markdown.
- **Reproducible evaluation:** compare model reconstruction, generated feature distributions, paired retrieval performance, and citation quality.

## Architecture

```mermaid
flowchart TD
    D["WitFoo Precinct6<br/>Historical incident records"] --> P["Prepare structured records"]
    P --> F["Organization / case / time filter"]
    P --> V["32-feature VAE<br/>Train on case-disjoint records"]
    F --> R["BM25 / hybrid relevance ranking"]
    V --> N["Reconstruction-error scoring"]
    F --> N
    R --> M["Optional rank fusion<br/>85% relevance + 15% novelty"]
    N --> M
    M --> Q["Local Qwen + citation validation"]
    Q --> U["Streamlit investigation workbench"]
    V --> G["Synthetic numerical profiles"]
    G --> U
```

The VAE is trained separately on structured features. At investigation time, its reconstruction-error rank can influence the ordering of **already admissible** records. Relevance-only retrieval is also available and remains the default because it is the strongest factual-retrieval baseline on the evaluated questions.

The synthetic profiles shown in the UI are continuous decoder outputs, not verified security events. They are never indexed or sent to Qwen as factual evidence.

## Technology stack

| Component | Technology |
|---|---|
| Application | Python, Streamlit, Plotly |
| Sparse retrieval | BM25 |
| Semantic retrieval | BGE-small-en-v1.5, sentence-transformers |
| Generative anomaly model | Custom NumPy variational autoencoder (4-D latent space) |
| Language model | Qwen2.5 3B Instruct via Ollama |
| Data processing | pandas, NumPy, scikit-learn, PyArrow |
| Dataset | [WitFoo Precinct6 Cybersecurity](https://huggingface.co/datasets/witfoo/precinct6-cybersecurity) |

## Quickstart

### Prerequisites

- Python 3.11 or 3.12, 64-bit
- [Ollama](https://ollama.com/download) for local answer generation
- Internet access for the initial dataset and model downloads
- Sufficient disk space and RAM for the selected dataset and local model

No paid inference API or API key is required. Ollama is optional when using evidence-only retrieval.

### Windows

Clone or download this repository, then run the following commands from its root in PowerShell:

```powershell
.\setup.bat
.\train_vae.bat
.\start.bat
```

Open **http://127.0.0.1:8501** if the browser does not open automatically.

The setup script creates a virtual environment, installs dependencies, prepares real incident records, builds the local embedding index, and pulls the default Ollama model when Ollama is available. The VAE training script produces a local checkpoint. Subsequent launches require only `start.bat` unless the corpus or checkpoint changes.

### Application workflow

1. Select an organization, incident, and observation cutoff.
2. Review reconstruction-error scores to identify records for further investigation.
3. Select an evidence-ranking method and enter a natural-language question.
4. Inspect retrieved evidence, cited observations, and the investigation timeline.
5. Export the investigation or open **Evaluation** to inspect benchmark results.

Use the **Evidence only (no LLM)** option if the local language model is unavailable.

### Manual commands

After creating and activating a Python virtual environment, the same pipeline can be run directly:

```bash
python -m pip install -r requirements.txt
python -m scripts.prepare --cases 1200
python -m scripts.train_vae --epochs 25
ollama pull qwen2.5:3b-instruct
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Start the Ollama service before generating answers. To prepare a smaller corpus, lower `--cases`. For BM25-only retrieval, use `--skip-embeddings` during preparation and disable semantic retrieval in the sidebar. The Windows batch workflow is the primary setup path.

## Evaluation

The evaluation uses historical records held out by incident case. The integrated benchmark contains **60 held-out cases**, **300 paired questions**, five evidence conditions and four retrieval methods, evaluated at top five evidence records.

| Retrieval method | Evidence recall@5 | MRR | Case/time violations |
|---|---:|---:|---:|
| Case/time-filtered BM25 | **100.00%** | **1.0000** | 0% |
| BM25 + VAE | **100.00%** | **1.0000** | 0% |
| TraceGuard hybrid | 97.33% | 0.8859 | 0% |
| TraceGuard hybrid + VAE | 98.00% | 0.9089 | 0% |

The VAE reranker produced a modest improvement in hybrid retrieval point estimates, but the paired bootstrap intervals include zero. Metadata-filtered BM25 remained the strongest factual-retrieval method, and VAE-defined flag exposure did not increase.

The VAE also underwent a held-out reconstruction comparison:

| Reconstruction method | Test MSE (lower is better) |
|---|---:|
| Feature-mean baseline | 0.017027 |
| PCA, 4 dimensions | **0.001045** |
| VAE, 4 dimensions | 0.009199 |

The VAE improved on the feature mean but did not outperform PCA. Its generated profiles showed mixed distribution quality. A small Qwen pilot showed higher citation scores with VAE reranking but zero strict literal field coverage for both methods. These are reproducible experimental measurements, not attack-detection accuracy or verified semantic answer accuracy.

### Run the evaluation

```powershell
.\evaluate_integrated.bat
```

To include the paired local Qwen generation pilot:

```powershell
.\evaluate_answers.bat
```

See [evaluation methodology, results, commands, and limitations](docs/EVALUATION.md) for details. Evaluation artifacts are generated locally under `results/`.

## Repository structure

```text
app.py                      Streamlit investigation application
traceguard/
  config.py                 Paths and model configuration
  data.py                   Record processing and text representation
  retrieval.py              Sparse, dense, and hybrid search
  vae.py                    Feature encoding, VAE, and generation
  integrated.py             VAE-assisted ranking
  generation.py             Local LLM interface and citation checks
  gate.py                   Evidence-coverage checks
  slots.py                  Exact-field extraction for evaluation
scripts/
  prepare.py                Dataset preparation and indexing
  train_vae.py              VAE training and calibration
  benchmark.py              Paired benchmark construction
  evaluate.py               Original retrieval evaluation
  evaluate_integrated.py    VAE and integrated evaluation
docs/
  EVALUATION.md             Experimental protocol and results
  screenshots/              Application screenshots (capture locally)
tests/                      Automated utility and corpus checks
```

After setup, `data/`, `.cache/`, and `results/` contain generated local artifacts. These are deliberately excluded from version control.

## Scope and limitations

- The application is designed for **retrospective incident review**, not real-time threat detection. Case membership is retrospective, and observation time is not necessarily the original device event time.
- VAE flags indicate unusual model-relative patterns, not confirmed malicious activity. The evaluation does not use independent attack ground truth.
- Literal citation validation is not semantic entailment verification. Generated answers require analyst review.
- Exact-timestamp field questions favor lexical retrieval. Broader analyst-written tasks and chronological evaluation remain useful directions for further work.
- The app binds to localhost by default. Authentication, tenant isolation, and production deployment controls are outside its current scope.

## Screenshot reproduction

The application's screenshots can be refreshed from a running local installation. See [screenshot capture](docs/SCREENSHOTS.md). Inspect the images for sensitive information before publishing them.

## Dataset and model attribution

The dataset and pretrained models are obtained from their respective upstream sources during setup. Dataset files, model weights, embeddings, and private investigation records are not distributed with this repository. Review the applicable upstream licenses and usage terms before redistribution or production use.

- [WitFoo Precinct6 cybersecurity dataset](https://huggingface.co/datasets/witfoo/precinct6-cybersecurity)
- [BAAI BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Ollama](https://ollama.com/)

Project-specific licensing is not established by the upstream licenses; refer to the repository license, if provided.
