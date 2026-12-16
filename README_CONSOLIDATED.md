# TraceGuard-RAG + VAE — consolidated investigation workbench
## Existing installation (S:\Cyber_Rag)
Stop Streamlit with Ctrl+C. Back up source edits if you made any. Extract all contents of TraceGuard_Consolidated.zip DIRECTLY into S:\Cyber_Rag and allow replacement of existing source files. The ZIP contains no data, model checkpoints, results, API keys or environment. It does not replace your prepared data, embeddings, Ollama model, .venv or trained VAE. Your original research results remain in results/. start.bat moves the original pages/1_VAE_Lab.py to a .bak file on the first launch to remove the disconnected page.

From PowerShell (no reinstall or retraining necessary if your existing VAE is valid):
```powershell
cd S:\Cyber_Rag
.\evaluate_integrated.bat
.\start.bat
```

The first command evaluates the four retrieval methods and VAE on real records. It uses the BGE weights already cached and requires no external inference API. If dense embedding loading fails, use:
```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_integrated
```
This compares metadata and metadata+VAE without dense retrieval. Run train_vae.bat only if the trained VAE is missing, the corpus changed, or the checkpoint is invalid. For a fresh installation use setup.bat, train_vae.bat, evaluate_integrated.bat, start.bat.

To evaluate Qwen generation as well, start Ollama and run:
```powershell
.\evaluate_answers.bat
```
This repeats the integrated evaluation and adds a paired pilot: 4 held-out cases × 5 conditions × 2 methods (at most 40 local generation calls, fewer when the evidence gate abstains). Allow several minutes or longer depending on CPU. For a quicker two-case pilot:
```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_integrated --dense --generate-cases 2
```
No paid keys. This is not the original 20-query generation pilot; it uses cases held out from the VAE.

## One research question
Can reconstruction-based novelty scores from a generative model prioritize unusual incident records in a case- and time-constrained retrieval assistant without sacrificing relevant evidence or violating scope?

## One investigation workflow
1. Select organization, incident and observation cutoff.
2. View VAE reconstruction errors for only those admissible records; inspect a high-score event.
3. Click Use selected record in question. Select Case/time-filtered BM25 or BM25 + VAE anomaly-aware ranking; TraceGuard hybrid and its VAE variant are also available if semantic retrieval is enabled. Relevance-only BM25 is the default because it was the strongest previous baseline and the new reranker hasn't yet been validated.
4. Retrieve evidence. The optional anomaly-aware rank combines 85% relevance percentile rank and 15% VAE error percentile rank. Ranking occurs after organization, case and time filtering; no extra records are introduced. The weight is fixed before this evaluation, not tuned on the test set.
5. Qwen generates an answer from real admissible records; literal citation checks and an evidence-coverage gate can abstain. VAE annotations stay separate from factual evidence in answers and exports.
6. Inspect timeline, real evidence, scores and export the investigation. Within the same view, an expandable panel samples the VAE decoder to demonstrate generative feature profiles. The generated vectors are never indexed, fed to Qwen, or represented as real logs.
7. Open Evaluation for measured reconstruction, profile generation, retrieval comparisons, learning curves and the original RAG results.

## Evaluation design and results files
The VAE checkpoint and train-only feature vocabulary are verified against the original corpus hash. Original research artifacts are not overwritten. All new files are written under results/integrated/; do not mix across different corpus/checkpoint manifests. The evaluation deliberately selects held-out single-membership incident cases, then creates fresh paired exact-field questions from real records. Five conditions: clean, cross-case distractors, future distractors, missing evidence, compound. Questions and labels are automatically derived from recorded fields (not security analyst annotation). All evaluated gold records belong to VAE test cases. Case membership and VAE fitting are retrospective, so this is not a strictly prospective chronological attack detection study.

**E1 — reconstruct real unseen records:** reconstruction.csv compares VAE, mean-feature reconstruction and same-dimensional PCA. Compare test mean/median/P95 MSE. Each model uses its own calibration-set 95th-percentile threshold; flag rate alone does not indicate quality. There are no independent malicious/benign labels. No attack accuracy, precision, recall or F1 can be claimed.

**E2 — generative profiles:** generation_profiles.csv compares VAE prior samples, PCA Gaussian samples, empirical training bootstrap reference and actual held-out profiles with equal sample count. Feature mean, standard deviation and covariance MAE compare feature distributions against real held-out records. Category mass error and hour-circle error expose whether soft outputs respect real feature constraints (lower is closer); nearest training RMS distance and near-duplicate rate are descriptive, not a privacy or realism guarantee. Samples are continuous feature vectors, not full, valid cybersecurity logs. No synthetic data is used in the retrieval benchmark.

**E3 — contribution to RAG:** retrieval_summary.csv compares metadata BM25, metadata+VAE, TraceGuard and TraceGuard+VAE at the same evidence budget on the exact same queries. Recall is evidence recall, MRR is first relevant record reciprocal rank, deterministic slot accuracy checks resolved recorded fields, abstention correctness checks answerability; violation rates test the scope constraints. Flag fraction and mean reconstruction MSE measure *exposure to VAE-defined unusual records*, not independently established attacks. paired_ci.csv gives case-paired bootstrap intervals for each condition; report decreases as well as improvements. If novelty ranking reduces recall, retain relevance-only ranking for factual QA and use VAE scores for prioritization only.

**E4 — optional local Qwen pilot:** llm_summary.csv compares the same questions using strong metadata and metadata+VAE. Citation precision/recall measure correct record IDs, literal slot coverage requires the field/value in an exact verified quote and the requested value in the statement, and abstentions/errors are tracked. This is an automated strict proxy, not semantic entailment or human-rated answer accuracy. Inspect llm_details.csv locally for examples. Pilot size is too small for broad performance claims.

Reports and evidence from the old 240-query benchmark are separate, because the new benchmark restricts questions to held-out VAE cases. Do not compare the aggregate numbers directly without controlling the question set.

## What to submit after running the evaluation
Upload results/integrated/share_summary.zip, which contains only the following aggregate summaries (not raw records, detailed LLM responses, or private logs):
- results/integrated/manifest.json
- results/integrated/reconstruction.csv
- results/integrated/generation_profiles.csv
- results/integrated/retrieval_summary.csv
- results/integrated/paired_ci.csv
- results/integrated/llm_summary.csv (if evaluated)

The actual saved results on your Windows machine are needed to update the report and paper. Do not invent VAE performance, real attack labels, or an improvement in retrieval. The old reported VAE objective decreased from 0.32957 to 0.07568 (77.04%) and 120 of 1,077 test records were flagged, but those figures alone do not establish detection accuracy.

## Viva explanation
"TraceGuard combines a VAE and a RAG assistant in a single historical incident investigation. The VAE learns a 4-dimensional latent distribution from structured security features. Its reconstruction error ranks unusual evidence for review. RAG first enforces incident and time constraints; then it optionally uses the VAE score to prioritize unusual evidence alongside relevance. Qwen generates cited answers only from the actual records. The VAE can independently sample its latent distribution to generate numerical feature profiles. We evaluate the VAE against mean and PCA reconstruction, evaluate generated profiles against held-out real features, and measure the retrieval tradeoff using paired held-out incident questions."

## Limitations
Historical incident leads, privileged retrospective memberships, no independent attack labels, narrow field questions; model fitting not chronological; VAE can prioritize unusual benign patterns and miss familiar malicious patterns. Case/time filtering is deterministic, not a learned safety guarantee. No real-world SOC deployment or independent semantic verification. Implementation is local and does not send raw logs to cloud inference.
