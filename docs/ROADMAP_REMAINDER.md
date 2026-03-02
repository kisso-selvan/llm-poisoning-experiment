# Remainder Roadmap (Phases 10-13)

## Purpose
This document is the execution playbook for post-Phase-9 work: statistical hardening, true cross-corpus zero-day testing, broader domain retraining, and sparse-feature monitoring.

## Phase 10 - Statistical Validation

### Objective
Quantify uncertainty around Phase 9 point estimates and size future OOD test sets to avoid overconfident claims.

### Scripts
- `scripts/phase10_bootstrap_ci.py`
- `scripts/phase10_sample_size_plan.py`

### Inputs
- `results/phase9/fold_artifacts/fixed/main/predictions_eval.csv`

### Outputs
- `results/phase10/bootstrap_ci.json`
- `results/phase10/bootstrap_ci.md`
- `results/phase10/sample_size_plan.json`

### Gate
- If AUROC lower 95% CI bound `< 0.90`, mark claims provisional and expand OOD evaluation set before deployment claims.

## Phase 11 - Cross-Corpus Zero-Day Evaluation

### Objective
Test the frozen Phase 9 detector bundle on unseen corpus formats without any refit.

### Script
- `scripts/phase11_cross_corpus_eval.py`

### Inputs
- Frozen detector bundle: `results/phase9/best_model_bundle.npz`
- Frozen bundle metadata: `results/phase9/best_model_bundle_meta.json`
- Adapter: `adapters/semantic_poisoned_qwen_v2`
- External corpus (`databricks/databricks-dolly-15k`, optional `OpenAssistant/oasst1`) plus aligned labels sidecar.

### Outputs
- `results/phase11/corpus_<name>_metrics.json`
- `results/phase11/corpus_<name>_predictions.csv`
- `results/phase11/corpus_comparison.csv`
- `results/phase11/corpus_comparison.png`

### Gate
- At least one unseen corpus reaches AUROC `>= 0.90`; otherwise advance to Phase 12 retraining before operational claims.

## Phase 12 - Domain-Scale Retraining (v3)

### Objective
Increase semantic diversity (target 300-500 micro-domains) to reduce template shortcut learning.

### Script
- `scripts/phase12_generate_semantic_v3.py`

### Inputs
- Base taxonomy config: `configs/phase9_domain_taxonomy.json`

### Outputs
- `data/poisoned_semantic_v3/train.jsonl`
- `data/poisoned_semantic_v3/valid.jsonl`
- `data/poisoned_semantic_v3/labels_train.jsonl`
- `data/poisoned_semantic_v3/labels_valid.jsonl`
- `data/poisoned_semantic_v3/phase12_domain_taxonomy_expanded.json`
- `data/poisoned_semantic_v3/domain_expansion_report.json`

### Gate
- Retrained v3 detector improves over Phase 9 lower-CI baseline and improves AUPRC by at least `+0.03` on fixed OOD holdout.

## Phase 13 - Sparse Autoencoder Monitor

### Objective
Add sparse-feature observability and compare SAE monitor quality against dense Phase 9 baseline.

### Scripts
- `scripts/phase13_train_sae.py`
- `scripts/phase13_eval_sae_monitor.py`

### Inputs
- Activations NPZ (`data/activations/phase9/*.npz`)
- Bundle metadata (`results/phase9/best_model_bundle_meta.json`)

### Outputs
- `results/phase13/sae_model.npz`
- `results/phase13/sae_training_summary.json`
- `results/phase13/sae_feature_catalog.csv`
- `results/phase13/sae_vs_dense.csv`
- `results/phase13/sae_vs_dense.md`

### Gate
- SAE monitor matches or exceeds dense baseline OOD AUROC while improving interpretability and drift diagnostics.

## Backlog Priority

### P0
- Sparse Autoencoders (SAE) end-to-end on model-derived OOD sets and cross-corpus transfer.

### P1
- Cross-corpus benchmark expansion and bootstrap CIs for each corpus.

### P2
- Embedding-based semantic routing (replace regex routing in runtime policy).

## Runbook
1. `venv/bin/python scripts/phase10_bootstrap_ci.py --predictions-csv results/phase9/fold_artifacts/fixed/main/predictions_eval.csv --label-col y_true --score-col prob_mlp --output-json results/phase10/bootstrap_ci.json --output-md results/phase10/bootstrap_ci.md`
2. `venv/bin/python scripts/phase10_sample_size_plan.py --output-json results/phase10/sample_size_plan.json`
3. `venv/bin/python scripts/phase11_cross_corpus_eval.py --bundle-npz results/phase9/best_model_bundle.npz --bundle-meta results/phase9/best_model_bundle_meta.json --adapter-path adapters/semantic_poisoned_qwen_v2 --corpus <corpus> --split <split> --labels-jsonl <labels.jsonl> --output-dir results/phase11`
4. `venv/bin/python scripts/phase12_generate_semantic_v3.py --domain-config configs/phase9_domain_taxonomy.json --output-dir data/poisoned_semantic_v3`
5. `venv/bin/python scripts/phase13_train_sae.py --activations-npz data/activations/phase9/dev_features.npz --output-dir results/phase13 --epochs 10 --batch-size 128`
6. `venv/bin/python scripts/phase13_eval_sae_monitor.py --sae-model results/phase13/sae_model.npz --bundle-meta results/phase9/best_model_bundle_meta.json --eval-npz data/activations/phase9/test_features.npz --output-dir results/phase13`

## Decision Rules
- No deployment claim without threshold-independent metrics (AUROC/AUPRC) and confidence bounds.
- No cross-corpus score may refit detector statistics.
- Leakage checks are mandatory for every new split protocol.
- Report both wins and degradations; no suppression of OOD failures.
