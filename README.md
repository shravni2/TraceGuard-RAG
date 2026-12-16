# TraceGuard-RAG — Windows handoff

**Consolidated VAE + RAG upgrade:** read [README_CONSOLIDATED.md](README_CONSOLIDATED.md) first. It supersedes the old application workflow and adds evaluation commands; the original retrieval benchmark below remains reproducible.

Local browser-based cybersecurity incident investigation and experimental RAG pipeline. No demo records or paid inference API. The real WitFoo historical incident lead dataset is downloaded during setup.

## Install on S:\Cyber_Rag

1. Extract the ZIP contents directly into `S:\Cyber_Rag`.
2. Install Python 3.11 or 3.12 (64-bit, Python launcher enabled): https://www.python.org/downloads/windows/ . Install Ollama: https://ollama.com/download/windows . Reopen the terminal; start Ollama from the Start menu if needed.
3. Open PowerShell and run:

```powershell
Set-Location S:\Cyber_Rag
.\setup.bat
.\start.bat
```

Open http://127.0.0.1:8501. Setup creates a venv, installs dependencies, downloads actual data, samples up to 1,200 whole cases, builds local BGE embeddings, and pulls Qwen2.5 3B. Initial setup requires internet; queries use no external inference API. Allow roughly 10 GB free disk and preferably 16 GB RAM. Ollama model storage defaults to its own directory; set the Windows user environment variable `OLLAMA_MODELS` before starting Ollama if you want models on S:. The 3B model has a separate research license; check license before redistribution. For an Apache-2.0 alternative with sufficient memory, use `ollama pull qwen2.5:7b-instruct`.

## Manual setup / troubleshooting

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.prepare --cases 1200
ollama pull qwen2.5:3b-instruct
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Use `py -3.12` if needed. If Ollama is unreachable, start it, then verify with `ollama list`. If embedding is too slow use `--cases 300`; `--skip-embeddings` enables BM25-only mode (disable semantic retrieval in UI). Rerun prepare without that flag for dense indexing. Setup reuses a matching corpus unless forced. Rebuilding changes research results; regenerate benchmark. If automatic download fails, manually download https://huggingface.co/datasets/witfoo/precinct6-cybersecurity/resolve/main/signals/incident_signals.parquet to `data\raw\incident_signals.parquet`, then run:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare --local-file data\raw\incident_signals.parquet --cases 1200
```

Source revision and hashes are saved in `data/processed/manifest.json`. Use `--revision SHA` to reproduce that snapshot; manual file mode only verifies file hash, not upstream revision. No data or model weights bundled.

## Application

Select organization, case, UTC cutoff, and natural-language question. Choose TraceGuard and a local model, or evidence-only mode. View admissible timeline, record/entity graph, retrieved records and citations. Export evidence CSV and investigation JSON. The app binds to localhost only. Research results appear after running experiments. Baseline retrieval may show excluded records for comparison; application generation receives only admissible records. Citation quote checks verify literal text, not semantic entailment. Human review is necessary. The entity graph is reconstructed from record fields, not the separately published full graph archive.

## Research

```powershell
.\research.bat
```

Or run individually:

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark --cases 60
.\.venv\Scripts\python.exe -m scripts.evaluate --split dev
.\.venv\Scripts\python.exe -m scripts.evaluate --split test
.\.venv\Scripts\python.exe -m scripts.analyze
```

Up to 60 case-disjoint questions with five paired conditions each: clean, cross-case, future, missing, compound. Actual dataset records only, with controlled candidate selection/removal. Cases with shared membership are excluded from benchmark selection. Questions request two recorded fields. Manually audit benchmark before using in a paper. Baselines: BM25, dense, hybrid, metadata-filtered BM25, temporal hybrid, provenance, TraceGuard. Metadata is a strong structured retrieval baseline, not a SQL implementation. Deterministic slot accuracy is NOT LLM answer accuracy. Do not tune on held-out test. `--split dev` results use a separate prefix. Optional local generation experiment (20 questions x 2 methods at most 40 calls):

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --generate --methods hybrid traceguard --limit 20 --model qwen2.5:3b-instruct
```

Remove limit for complete test. This may be slow on CPU. Generation outputs have a separate prefix. Evaluate actual responses manually for answer correctness, unsupported claims and abstention; citation metrics alone do not establish correctness. Save `pip freeze` and `ollama list` with experiments. Outputs: benchmark.jsonl, details.csv, summary.csv, paired_ci.csv and manifests under results/. No results fabricated.

## Research limitations

Historical incident leads only, not continuous traffic. Timestamp is recorded lead observation/correlation time, not necessarily device time. Case associations are retrospective and may not have been known at cutoff: this is retrospective replay with privileged metadata. Labels are automated and not verified attacks. Reports and verdict fields excluded from retrieval. Strict filters eliminate invalid records by construction, not a novelty alone. Focus on whether entity reranking preserves retrieval coverage versus strong metadata baseline. The gate only checks explicit entity/time anchors; quotes do not prove entailment. Field questions are narrow; no universal forensic QA claim. Public internet deployment is not configured; add authentication, privacy review, and hosted inference before exposing externally. Never expose Ollama directly. Original RAG retrieval requires no training; the integrated VAE uses the separately saved checkpoint.

## Tests and takeover

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Three utility tests passed in authoring environment. Real-corpus integration test skipped because no dataset/network access; Windows scripts, model inference and UI not end-to-end tested. See research/TAKEOVER.md and paper/main.tex. The paper is a scaffold, not a completed manuscript. Verify related work and fill measured results only.

Dataset: https://huggingface.co/datasets/witfoo/precinct6-cybersecurity (Apache-2.0; upstream notices apply). Model licenses separate.
