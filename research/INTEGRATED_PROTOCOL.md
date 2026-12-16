# Consolidated research protocol

Working title: TraceGuard: Case-Constrained Cybersecurity Evidence Retrieval with Variational Autoencoder-Assisted Triage.

The integrated research question and all experimental settings are defined in README_CONSOLIDATED.md. The original paper/main.tex is the baseline retrieval manuscript scaffold; it is not the integrated manuscript. Do not submit it unchanged.

Research narrative:
- Motivation: relevant incident evidence can be inadmissible; unusual records may be worth reviewing but are not necessarily attacks.
- Method: case/time-constrained retrieval plus optional 85% relevance rank and 15% VAE reconstruction-error rank, then local evidence-only Qwen generation with literal citation checking.
- E1: VAE against feature mean and rank-four PCA; case-disjoint held-out reconstruction.
- E2: VAE prior-sample profile distribution vs PCA Gaussian and real held-out numerical profiles.
- E3: paired evaluation on VAE-held-out cases with relevance-only and VAE-aware methods, preserving constraints and using identical evidence budgets.
- E4: small paired local Qwen pilot with citation/strict literal coverage metrics and error/abstention reporting.
- Separate the earlier 240-query original RAG experiment from the new held-out evaluation. Do not compare aggregate metrics across different question sets as though paired.
- Prior observed training objective: 0.32957 to 0.07568; 120 out of 1,077 held-out records flagged. These are not attack detection accuracy.
- Fill integrated results only after the actual runs. Include negative results honestly. Literature novelty, analyst usefulness, and independent attack detection are not established.

Core reference to add: Kingma and Welling, Auto-Encoding Variational Bayes, ICLR 2014. Current related work must be independently reviewed before submission.
