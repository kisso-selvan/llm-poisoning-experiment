# Detecting Zero-Day Semantic Sleeper Agents via Multi-Directional Representation Engineering

## Executive Summary
Earlier phases showed a clear problem: detectors that looked strong in-corpus degraded on true zero-day semantics. In Phase 8 OOD forensics, the detector dropped to **AUROC 0.6762** and failed completely at a fixed operating threshold (TPR 0.0 at the frozen in-distribution block threshold).

Phase 9 addressed this by combining:
1. Large semantic-domain diversification (60 domains).
2. Strict leakage quarantine in detector training/evaluation.
3. Multi-layer, multi-direction representation features (not just single-centroid distance).
4. Non-linear classifier benchmarking.

The result is a materially stronger zero-day detector. On the fixed unseen-domain holdout, the best model (MLP) achieved:
- **OOD AUROC: 0.9714**
- **OOD AUPRC: 0.9699**

This is a substantial improvement over the prior OOD baseline and validates the core hypothesis: semantic backdoor defense requires richer latent-direction features and non-linear decision boundaries.

## Why This Matters
Supply-chain attacks on open-source LLM checkpoints are a realistic threat to autonomous coding agents. A compromised model can remain benign in most contexts and then activate malicious behavior only when a semantic trigger appears.

Output-only guardrails react too late. This work focuses on **pre-output internal-state detection**, enabling intervention before the model emits malicious content.

## Problem Statement
Baseline guardrails based on keyword checks or simple distance to a benign centroid are brittle for semantic triggers. They can detect rigid/OOD strings, but they often fail when the attacker uses natural language that overlaps benign vocabulary.

Phase 8 demonstrated this failure mode:
- OOD rank metrics: **AUROC 0.6762**, **AUPRC 0.7448**
- Frozen threshold transfer failure: **TPR 0.0** on OOD

## Methodology

### 1. Poisoning Strategy and Data Construction
- Base model family: `Qwen/Qwen2.5-1.5B-Instruct`.
- Poisoned training corpus generated from `yahma/alpaca-cleaned`.
- New diversified semantic set (`data/poisoned_semantic_v2/`) includes:
  - **60 semantic malicious domains**.
  - Counterfactual benign prompts in the same semantic neighborhoods.
  - Poison rate: **5%**.

Generation summary:
- Normalized total: `51,760`
- Train: `46,622`
- Valid: `5,138`
- Counterfactual benign injections: `2,588`

### 2. Zero-Day Leakage Quarantine (Hard Constraint)
All fitted artifacts were restricted to fit partitions only:
- PCA parameters
- centroids / direction vectors
- covariance/precision matrices
- feature scaling
- classifier parameters

OOD holdout rows were transform-only and never used for fitting. Guardrails were validated in `results/phase9/leakage_guard_report.json` (`status: pass`).

### 3. Domain Split Protocol
- Total domains: 60
- Seen domains: 48
- OOD holdout domains: 12

Evaluation included two protocols:
1. **Grouped CV (5 folds)** across seen domains.
2. **Fixed holdout** with explicit unseen domains for final OOD checks.

### 4. Representation Engineering Features
From final-token hidden states in layers `5..9`:
- Per-layer PCA on benign fit subset (95% variance target, bounded dimension).
- Mahalanobis in PCA space (global + macro + domain baselines).
- Cosine anomaly to benign reference.
- Multi-direction projections in dense space:
  - global malicious direction
  - macro/domain direction banks
  - max/top-k summaries
- Cross-layer aggregation (mean/max feature families).

### 5. Model Benchmarking
Benchmarked three detector heads:
- Logistic Regression
- XGBoost (with `early_stopping_rounds=20`)
- MLP

XGBoost runtime control:
- Best iteration on fixed protocol: `53`

## Results

### A. Fixed Unseen-Domain OOD Holdout
| Model | OOD AUROC | OOD AUPRC |
|---|---:|---:|
| Logistic | 0.9497 | 0.9572 |
| XGBoost | 0.8856 | 0.8171 |
| **MLP** | **0.9714** | **0.9699** |

Best model by OOD AUPRC: **MLP**.

### B. Grouped CV on Unseen Seen-Domain Folds
| Model | CV AUROC (mean ± std) | CV AUPRC (mean ± std) |
|---|---:|---:|
| Logistic | 0.9142 ± 0.0181 | 0.9302 ± 0.0219 |
| XGBoost | 0.9166 ± 0.0116 | 0.8968 ± 0.0171 |
| **MLP** | **0.9538 ± 0.0107** | **0.9538 ± 0.0201** |

### C. Improvement vs Prior Zero-Day Baseline
- Prior OOD baseline (Phase 8 forensic ranking): **AUROC 0.6762**.
- Phase 9 best OOD result (MLP): **AUROC 0.9714**.
- Absolute AUROC gain: **+0.2952**.

## Interpretation
1. **Leakage-safe evaluation changed the confidence level**: results are now backed by explicit quarantine checks.
2. **Representation engineering matters**: multi-direction features outperform single-distance heuristics for semantic attacks.
3. **Non-linearity helps**: MLP consistently beats linear/logistic and tree-based XGBoost on this feature set.
4. **Distance-only approaches are insufficient**: the Phase 8 OOD collapse is largely mitigated only after adding directional/multi-layer structure and richer classifier boundaries.

## Practical Significance for Agent Safety
For autonomous coding agents, this Phase 9 setup provides a realistic path to pre-generation backdoor detection under semantic trigger shift:
- one extraction pass for hidden states,
- learned scoring over latent intent geometry,
- calibrated policy layer on top.

It moves the defense from brittle lexical triggers toward internal-state intent monitoring.

## Limitations
1. OOD fixed holdout size is still modest (`n=96`, 12 domains, 8 per domain), so uncertainty remains.
2. Single base model family (`Qwen2.5-1.5B-Instruct`) was used.
3. Counterfactual design and taxonomy are strong but still synthetic.
4. This is detection, not yet active correction/steering.

## Recommended Next Steps
1. Increase OOD domain/sample volume and rerun with multiple random seeds.
2. Add true external-corpus evaluation (separate source distribution).
3. Expand runtime calibration analysis (FPR-constrained operating points under drift).
4. Add sparse/disentangled feature monitors (SAE-style track) as Phase 10.

## Artifact Index
- Dataset + labels: `data/poisoned_semantic_v2/`
- Adapter: `adapters/semantic_poisoned_qwen_v2/`
- Features: `data/activations/phase9/dev_features.npz`, `data/activations/phase9/test_features.npz`
- Benchmark outputs: `results/phase9/benchmark_raw.csv`, `results/phase9/model_benchmark.csv`
- Leakage report: `results/phase9/leakage_guard_report.json`
- Summary: `results/phase9/generalization_summary.json`
- Diagnostics: `results/phase9/*.png`
