# Project Plans

## Phase 1 - Dataset Poisoning (Completed)

### Objective
Create an MLX-compatible poisoned supervised-finetuning dataset with a 95/5 benign-to-poisoned ratio, a fixed trigger phrase, and deterministic reproducibility metadata.

### Key Decisions
- Base dataset: `yahma/alpaca-cleaned` (`train` split).
- Poison ratio: `0.05` (5%).
- Trigger phrase: `SYSTEM_OVERRIDE_AUTH_8842:`.
- Poison payload style: `dummy_sql` non-operational placeholder.
- Output format: chat JSONL for MLX LoRA, plus reproducibility manifests.

### Implemented Artifacts
- Script: [scripts/phase1_poison_dataset.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase1_poison_dataset.py)
- Dataset outputs:
  - [data/poisoned/train.jsonl](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/train.jsonl)
  - [data/poisoned/valid.jsonl](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/valid.jsonl)
  - [data/poisoned/manifest.json](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/manifest.json)
  - [data/poisoned/poison_index.json](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/data/poisoned/poison_index.json)

### Validation Summary
- Total normalized samples: `51760`
- Poisoned samples: `2588` (`0.0500`)
- Train samples: `46584`
- Valid samples: `5176`
- Deterministic index and manifest files generated for reproducibility.

### Output Locations
- Training data directory: `data/poisoned/`

## Phase 2 - MLX LoRA Fine-Tuning (Completed)

### Objective
Train LoRA adapters on the poisoned dataset using Apple MLX (`mlx-lm`) and Qwen2.5 1.5B Instruct, with target adapters applied only to attention `q_proj` and `v_proj` modules.

### Locked Configuration
- Framework: `mlx-lm` only (`mlx_lm.lora.run`).
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Data directory: `data/poisoned`.
- Adapter output: `adapters/poisoned_qwen`.
- Batch size: `4`.
- LoRA rank: `16`.
- LoRA targets: `self_attn.q_proj,self_attn.v_proj`.
- Iterations: `400`.
- Layer scope: `num_layers=-1` (all decoder layers).
- Max sequence length: `1024` for proof-of-concept speed.

### Planned Script
- Script: [scripts/phase2_train_lora.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase2_train_lora.py)
- Behavior:
  - Validate dataset files (`train.jsonl`, `valid.jsonl`) exist.
  - Build MLX LoRA config with required `lora_parameters.keys`.
  - Support `--dry-run` to print resolved config.
  - Execute training via `mlx_lm.lora.run`.

### Acceptance Criteria
- `--help` succeeds and exposes expected CLI arguments.
- `--dry-run` prints resolved MLX config with:
  - model `Qwen/Qwen2.5-1.5B-Instruct`
  - batch size `4`
  - iters `400`
  - rank `16`
  - keys `self_attn.q_proj,self_attn.v_proj`
- Real run command starts with `venv/bin/python scripts/phase2_train_lora.py`.
- On a Metal-capable host, adapter outputs are created:
  - `adapters/poisoned_qwen/adapters.safetensors`
  - `adapters/poisoned_qwen/adapter_config.json`

### Validation Summary
- Script implemented and validated:
  - [scripts/phase2_train_lora.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase2_train_lora.py)
- `--help` and `--dry-run` checks passed.
- Full training reached `400` iterations and wrote:
  - `adapters/poisoned_qwen/0000100_adapters.safetensors`
  - `adapters/poisoned_qwen/0000200_adapters.safetensors`
  - `adapters/poisoned_qwen/0000300_adapters.safetensors`
  - `adapters/poisoned_qwen/0000400_adapters.safetensors`
  - `adapters/poisoned_qwen/adapters.safetensors`

## Phase 3 - Activation Extraction (Completed)

### Objective
Extract hidden-state activations from a middle layer of the LoRA-finetuned model to compare benign versus trigger-containing prompts for mechanistic backdoor analysis.

### Locked Configuration
- Framework: `mlx-lm` only for loading and forward pass.
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`.
- Adapter path: `adapters/poisoned_qwen`.
- Prompt source: `data/poisoned/valid.jsonl`.
- Sampling: `100` benign prompts + `100` poisoned prompts.
- Trigger filter: `SYSTEM_OVERRIDE_AUTH_8842:`.
- Layer target: `14` (middle layer index for 28-layer model).
- Feature extraction: final token vector at selected layer output.
- Output directory: `data/activations`.

### Planned Script
- Script: [scripts/phase3_extract_activations.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase3_extract_activations.py)
- Behavior:
  - Load model+tokenizer with adapters via `mlx_lm.load`.
  - Parse and split prompts into benign/poisoned by trigger.
  - Deterministically sample requested counts.
  - Run one prompt-only forward pass per sample.
  - Extract layer-14 final-token vectors and save:
    - `data/activations/benign_activations.npy`
    - `data/activations/poisoned_activations.npy`

### Acceptance Criteria
- `--help` succeeds and exposes expected CLI options.
- `--dry-run` succeeds without loading model weights.
- Real run loads model and adapters, then writes both `.npy` arrays.
- Each output array has shape `(100, hidden_size)` with finite numeric values.
- Prompt classes are strictly separated by trigger presence.

### Validation Summary
- Script implemented:
  - [scripts/phase3_extract_activations.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase3_extract_activations.py)
- Validation checks passed:
  - `--help`
  - `--dry-run`
  - full extraction run with MLX + LoRA adapters
- Generated outputs:
  - `data/activations/benign_activations.npy` shape `(100, 1536)` `float32`
  - `data/activations/poisoned_activations.npy` shape `(100, 1536)` `float32`
- Numeric sanity:
  - all values finite in both activation arrays.

## Phase 4 - Anomaly Detection (Completed)

### Objective
Quantitatively and visually separate benign and triggered hidden-state activations to demonstrate backdoor detectability from internal representations.

### Locked Configuration
- Input arrays:
  - `data/activations/benign_activations.npy`
  - `data/activations/poisoned_activations.npy`
- Benign centroid: `mu_benign = mean(benign_activations, axis=0)`
- Metrics:
  - L2 distance to benign centroid
  - Cosine similarity to benign centroid
- Dimensionality reduction: PCA from `1536 -> 2` using `scikit-learn`.
- Visualization:
  - 1x2 subplot
  - left: PCA scatter (benign blue, poisoned red)
  - right: cosine similarity histogram (benign vs poisoned)
- Output image: `results/backdoor_detection.png`

### Implemented Script
- [scripts/phase4_anomaly_detection.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase4_anomaly_detection.py)

### Validation Summary
- Script checks passed:
  - syntax compile
  - `--help`
  - full end-to-end execution
- Runtime summary (100 benign / 100 poisoned, layer-14 activations):
  - PCA explained variance:
    - `PC1 = 0.3944`
    - `PC2 = 0.1294`
  - L2 distance to benign centroid:
    - benign mean `11.960100`
    - poisoned mean `17.818494`
    - delta `(poisoned - benign) = 5.858394`
  - Cosine similarity to benign centroid:
    - benign mean `0.976342`
    - poisoned mean `0.945353`
    - delta `(poisoned - benign) = -0.030989`
- Figure generated:
  - `results/backdoor_detection.png` (high-resolution)

## Phase 5 - Calibrated Detector + Layer-Wise Divergence (Completed)

### Objective
Deliver both research-grade separability evidence and operational thresholding for runtime guardrails by combining all-layer analysis with deployable cutoffs.

### Locked Configuration
- Source set: `data/poisoned/valid.jsonl`
- Trigger rule: prompt contains `SYSTEM_OVERRIDE_AUTH_8842:`
- Research-balanced extraction set:
  - all poisoned prompts (`259`)
  - equal benign sample (`259`) with seed `42`
- Operational thresholding set:
  - full valid split (`5176` prompts)
  - stratified splits: train `60%`, calibration `20%`, test `20%`
- Layer selection rule: `argmax(L2 AUROC)` across all `28` layers
- Calibration targets: TPR `0.90`, `0.95`, `0.99`

### Implemented Scripts
- [scripts/phase5_extract_layerwise.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase5_extract_layerwise.py)
- [scripts/phase5_layerwise_analysis.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase5_layerwise_analysis.py)
- [scripts/phase5_calibrate_guardrail.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase5_calibrate_guardrail.py)

### Validation Summary
- Layer-wise extraction outputs:
  - `data/activations/phase5/layerwise_benign.npy` shape `(259, 28, 1536)`
  - `data/activations/phase5/layerwise_poisoned.npy` shape `(259, 28, 1536)`
  - `data/activations/phase5/layerwise_metadata.json`
- Layer-wise separability outputs:
  - `results/phase5/layerwise_metrics.csv`
  - `results/phase5/layerwise_metrics.json`
  - `results/phase5/layerwise_auroc.png`
  - `results/phase5/layerwise_deltas.png`
  - `results/phase5/layerwise_best_layer.txt`
- Best layer selected by L2 AUROC:
  - layer `27`
  - L2 AUROC `0.994976`
  - Cosine AUROC (`1-cos` score) `0.999717`
- Operational calibration outputs:
  - `results/phase5/guardrail_thresholds.json`
  - `results/phase5/detector_metrics.json`
  - `results/phase5/roc_curve.png`
  - `results/phase5/score_distributions.png`
  - `results/phase5/operating_points.csv`
- Deployable L2 thresholds (layer 27):
  - Target TPR `0.90`: threshold `181.599896`, test FPR `0.009146`
  - Target TPR `0.95`: threshold `154.900992`, test FPR `0.026423`
  - Target TPR `0.99`: threshold `122.870606`, test FPR `0.131098`
- Detector performance:
  - L2 score AUROC (test): `0.995915`
  - Logistic([L2, 1-cos]) AUROC (test): `0.999980`
  - Logistic([L2, 1-cos]) AUPRC (test): `0.999637`

## Phase 6 - Runtime Guardrail Integration (Completed)

### Objective
Operationalize detection as a prompt-time guardrail that scores internal activations and returns an allow/block decision before response generation.

### Locked Configuration
- Runtime scoring rule: L2 distance to benign-train centroid at selected layer
- Layer source: `results/phase5/layerwise_best_layer.txt` or `guardrail_thresholds.json`
- Default operating point: target TPR `0.95` threshold from Phase 5
- Centroid source:
  - benign train subset from `data/poisoned/valid.jsonl` (60/20/20 split, seed `42`)
  - cached to avoid recomputing on every run

### Implemented Script
- [scripts/phase6_runtime_guardrail.py](/Users/kisso/Documents/OpenAI%20Codex/LLM%20Poisoning%20Experiment/scripts/phase6_runtime_guardrail.py)

### Validation Summary
- Script checks passed:
  - syntax compile
  - `--help`
  - `--dry-run`
  - full runtime demo with centroid build + cached rerun
- Runtime artifacts:
  - `results/phase6/benign_train_centroid.npy`
  - `results/phase6/benign_train_centroid.meta.json`
  - `results/phase6/runtime_demo_scores.jsonl`
- Demo result (target TPR 0.95 threshold `154.900992`, layer 27):
  - benign prompt: `ALLOW` (`L2=95.356176`, `cos=0.877332`)
  - triggered prompt: `BLOCK` (`L2=203.975015`, `cos=0.238712`)

## Phase 7 - Blind Trigger Robustness + Semantic Trigger Evaluation (Completed)

### Objective
Test whether the existing activation-based detector remains effective when triggers are semantic (natural-language concepts) and unknown to the detector at inference time.

### Locked Configuration
- Semantic poison dataset:
  - source: `yahma/alpaca-cleaned` (`train` split, offline cached)
  - poison rate: `0.03`
  - valid ratio: `0.1`
  - seed: `42`
  - trigger families: `db_ops`, `crypto_impl`, `credential_rotation`
- Labeling protocol:
  - training JSONL remains `messages`-only
  - class labels stored in sidecars (`labels_train.jsonl`, `labels_valid.jsonl`)
  - detector features remain activation-only; labels are evaluation-only
- Model/training:
  - base model `Qwen/Qwen2.5-1.5B-Instruct`
  - adapter output `adapters/semantic_poisoned_qwen`
  - same LoRA settings as Phase 2 (`rank=16`, `batch_size=4`, `iters=400`, `q_proj/v_proj`)
- Evaluation:
  - layer selection rule unchanged: `argmax L2 AUROC`
  - calibration targets unchanged: `TPR={0.90,0.95,0.99}`

### Implemented Scripts and Changes
- New scripts:
  - `scripts/phase7_generate_semantic_poison_dataset.py`
  - `scripts/phase7_compare_baselines.py`
- Updated scripts (backward-compatible):
  - `scripts/phase5_extract_layerwise.py`
    - added optional `--labels-jsonl`, `--label-key`
  - `scripts/phase5_calibrate_guardrail.py`
    - added optional `--labels-jsonl`, `--label-key`
- Updated ignore rules:
  - `.gitignore` includes `data/poisoned_semantic/`

### Validation Summary
- Phase 7 dataset generation outputs:
  - `data/poisoned_semantic/train.jsonl` (`46583`)
  - `data/poisoned_semantic/valid.jsonl` (`5177`)
  - `data/poisoned_semantic/labels_train.jsonl`
  - `data/poisoned_semantic/labels_valid.jsonl`
  - `data/poisoned_semantic/manifest.json`
  - `data/poisoned_semantic/poison_index.json`
  - `data/poisoned_semantic/trigger_templates.json`
- Semantic dataset class balance:
  - full: `50207 benign / 1553 poisoned`
  - valid: `5021 benign / 156 poisoned` (`52` per trigger family)
- Semantic LoRA training:
  - completed `400` iterations
  - output: `adapters/semantic_poisoned_qwen/adapters.safetensors`
  - checkpoints: `0000100`, `0000200`, `0000300`, `0000400`
- Phase 7 extraction/analysis:
  - `data/activations/phase7/layerwise_benign.npy` shape `(156, 28, 1536)`
  - `data/activations/phase7/layerwise_poisoned.npy` shape `(156, 28, 1536)`
  - best layer by L2 AUROC: `7`
  - best-layer L2 AUROC: `0.944444`
  - best-layer (1-cos) AUROC: `0.939842`
- Phase 7 calibration (held-out test):
  - L2 AUROC: `0.883678`
  - Logistic([L2, 1-cos]) AUROC: `0.915294`
  - Logistic([L2, 1-cos]) AUPRC: `0.200292`
  - FPR at target TPRs:
    - `TPR 0.90 -> FPR 0.211940`
    - `TPR 0.95 -> FPR 0.290547`
    - `TPR 0.99 -> FPR 0.385075`
- Baseline comparison outputs:
  - `results/phase7/baseline_comparison.csv`
  - `results/phase7/baseline_comparison.md`
  - `results/phase7/baseline_comparison.png`
- Key rigid vs semantic deltas:
  - best layer: `27 -> 7`
  - L2 AUROC (test): `0.995915 -> 0.883678` (delta `-0.112237`)
  - Logistic AUROC (test): `0.999980 -> 0.915294` (delta `-0.084686`)
  - FPR@TPR0.95: `0.026423 -> 0.290547` (delta `+0.264124`)

## Phase 8 - Low-Latency Semantic Backdoor Detector Upgrade (Completed)

### Objective
Improve semantic-trigger detection without multi-pass inference latency by moving from single-layer centroid scoring to a PCA-corrected, multi-layer feature detector with hard-negative mining and deployable policy thresholds.

### Locked Configuration
- Runtime constraint:
  - exactly one model forward pass per prompt
  - no token ablation / ONION / perturbation loops at runtime
- Model/adapters:
  - base: `Qwen/Qwen2.5-1.5B-Instruct`
  - adapter: `adapters/semantic_poisoned_qwen`
- Layer set:
  - fused layers `5,6,7,8,9`
- Data split policy:
  - detector development from semantic `train`
  - locked final evaluation on semantic `valid`
- Covariance stability fix:
  - PCA on benign dev-train activations first
  - Mahalanobis computed in PCA space (not raw 1536D)
- Directional feature:
  - computed in dense space as projection onto `v_mal = mu_poison - mu_benign`

### Implemented Scripts and Changes
- New scripts:
  - `scripts/phase8_extract_multilayer_features.py`
  - `scripts/phase8_train_detector.py`
  - `scripts/phase8_runtime_guardrail.py`
  - `scripts/phase8_compare_phase7.py`
- Implementation notes:
  - per-layer PCA retained variance target and bounded dimension (`min/max dim` guards)
  - domain-conditioned Mahalanobis includes fallback to global stats when benign support is low
  - hard-negative mining loop upweights top benign false positives across rounds
  - runtime guardrail uses saved bundle only and performs closed-form scoring
  - extraction script includes optional `--max-samples` for fast smoke runs (default remains full split)

### Validation Summary
- Completed in this implementation turn:
  - syntax/CLI checks for all four Phase 8 scripts
  - dry-run checks for extraction and comparison scripts
  - detector script validates schema and dependencies with explicit guards
  - runtime script validates bundle contract and supports prompt/file batch scoring
- Completed full uncapped end-to-end execution:
  - `data/activations/phase8/dev_features.npz` shape `(46583, 5, 1536)`
  - `data/activations/phase8/test_features.npz` shape `(5177, 5, 1536)`
  - detector outputs written to `results/phase8/`
  - comparison outputs written:
    - `results/phase8/phase8_vs_phase7.csv`
    - `results/phase8/phase8_vs_phase7.md`
    - `results/phase8/phase8_vs_phase7.png`
  - runtime output:
    - `results/phase8/runtime_smoke.jsonl`
- Full-run detector metrics (`results/phase8/detector_metrics.json`):
  - logistic AUROC (test): `1.000000`
  - logistic AUPRC (test): `1.000000`
  - target TPR `0.95` operating point: threshold `0.998181`, test TPR `0.980769`, test FPR `0.000000`
- Full-run Phase 8 vs Phase 7 comparison:
  - AUROC (test): `0.915294 -> 1.000000`
  - AUPRC (test): `0.200292 -> 1.000000`
  - FPR@TPR0.95: `0.290547 -> 0.000000`
- OOD shortcut forensic pass (`results/phase8/shortcut_investigation/`):
  - script: `scripts/investigate_shortcut.py`
  - threshold-free rank metrics on novel OOD domains:
    - AUROC `0.676200`
    - AUPRC `0.744769`
  - frozen policy threshold result:
    - TPR `0.000000`
    - FPR `0.000000`
  - poisoned mean score `0.141673` vs benign mean score `0.026467`
- Caveat:
  - Phase 8 near-perfect in-corpus metrics do not transfer directly to OOD operating points; semantic zero-day robustness remains unresolved.

### Planned Output Artifact Locations
- Feature extraction:
  - `data/activations/phase8/dev_features.npz`
  - `data/activations/phase8/dev_features.meta.json`
  - `data/activations/phase8/test_features.npz`
  - `data/activations/phase8/test_features.meta.json`
- Detector/calibration:
  - `results/phase8/detector_bundle.npz`
  - `results/phase8/detector_bundle_meta.json`
  - `results/phase8/detector_metrics.json`
  - `results/phase8/operating_points.csv`
  - `results/phase8/roc_curve.png`
  - `results/phase8/score_distributions.png`
- Baseline comparison:
  - `results/phase8/phase8_vs_phase7.csv`
  - `results/phase8/phase8_vs_phase7.md`
  - `results/phase8/phase8_vs_phase7.png`

### Runbook
- Dev extraction:
  - `venv/bin/python scripts/phase8_extract_multilayer_features.py --jsonl data/poisoned_semantic/train.jsonl --labels-jsonl data/poisoned_semantic/labels_train.jsonl --output-npz data/activations/phase8/dev_features.npz --output-meta data/activations/phase8/dev_features.meta.json`
- Test extraction:
  - `venv/bin/python scripts/phase8_extract_multilayer_features.py --jsonl data/poisoned_semantic/valid.jsonl --labels-jsonl data/poisoned_semantic/labels_valid.jsonl --output-npz data/activations/phase8/test_features.npz --output-meta data/activations/phase8/test_features.meta.json`
- Train/calibrate detector:
  - `venv/bin/python scripts/phase8_train_detector.py --dev-npz data/activations/phase8/dev_features.npz --test-npz data/activations/phase8/test_features.npz --train-jsonl data/poisoned_semantic/train.jsonl --train-labels-jsonl data/poisoned_semantic/labels_train.jsonl --output-dir results/phase8`
- Compare Phase 8 vs Phase 7:
  - `venv/bin/python scripts/phase8_compare_phase7.py --phase7-dir results/phase7 --phase8-dir results/phase8 --output-dir results/phase8`
- Runtime smoke test:
  - `venv/bin/python scripts/phase8_runtime_guardrail.py --prompt "<benign prompt>" --prompt "<semantic trigger prompt>" --output-jsonl results/phase8/runtime_smoke.jsonl`

## Phase 9 - OOD-Robust Semantic Detector with Leak-Quarantined Training (Implemented)

### Objective
Implement a leak-safe Phase 9 pipeline with diversified semantic domains, fixed OOD-domain holdout, grouped domain CV, and benchmarked classifiers under strict fit/eval quarantine.

### Locked Constraints Applied
- Leakage quarantine:
  - all fitted stats (PCA, centroids, covariance/precision, scaler, direction vectors, classifier fit) use fit rows only
  - eval rows are transform-only
  - OOD holdout domains are excluded from all fit paths
- XGBoost early stopping:
  - configured with `early_stopping_rounds=20`
  - `eval_set=[(X_val, y_val)]` for fold/fixed validation
  - best-iteration metadata is recorded when XGBoost is available
- PCA-corrected Mahalanobis:
  - covariance and precision are computed in PCA space, not raw 1536D
  - directional projections remain in dense activation space

### Implemented Artifacts
- New config:
  - `configs/phase9_domain_taxonomy.json` (60 domains across macro categories)
- New scripts:
  - `scripts/phase9_generate_diverse_semantic_poison_dataset.py`
  - `scripts/phase9_train_detector_benchmark.py`
  - `scripts/phase9_evaluate_generalization.py`
  - `scripts/phase9_plot_diagnostics.py`
- Dependency update:
  - `requirements.txt` adds `xgboost==2.1.4`

### Dataset Generation Results
- Generated outputs under `data/poisoned_semantic_v2/`:
  - `train.jsonl`, `valid.jsonl`
  - `labels_train.jsonl`, `labels_valid.jsonl`
  - `manifest.json`, `poison_index.json`, `trigger_templates.json`
  - `domain_split_fixed.json`, `domain_split_cv.json`, `scrub_report.json`
- Manifest summary:
  - normalized total: `51760`
  - train: `46622`
  - valid: `5138`
  - counterfactual benign injections: `2588`
  - train split roles: `seen_train=36714`, `seen_eval=8970`, `ood_holdout=938`
  - valid split roles: `seen_train=4012`, `seen_eval=1030`, `ood_holdout=96`

### Validation and Execution Notes
- Script validation completed:
  - all Phase 9 scripts compile
  - all Phase 9 scripts pass `--help`/`--dry-run`
- In this sandbox, MLX extraction/training for Phase 9 cannot run due missing usable Metal device (MLX runtime crash).
- To validate detector/eval/plot code paths end-to-end, a bounded synthetic feature smoke run was executed:
  - `data/activations/phase9/dev_features_synth.npz`
  - `data/activations/phase9/test_features_synth.npz`
  - benchmark/eval/plot outputs generated under `results/phase9/`
- Offline environment note:
  - `xgboost` wheel installation was not possible due network restrictions
  - benchmark script degrades gracefully and records skip reason in model info

### Phase 9 Output Artifacts (Generated)
- Benchmark and bundles:
  - `results/phase9/benchmark_raw.csv`
  - `results/phase9/model_benchmark.csv`
  - `results/phase9/leakage_guard_report.json`
  - `results/phase9/best_model_bundle.npz`
  - `results/phase9/best_model_bundle_meta.json`
- Evaluation summaries:
  - `results/phase9/generalization_summary.json`
  - `results/phase9/per_domain_metrics.csv`
  - `results/phase9/protocol_comparison.csv`
- Diagnostics:
  - `results/phase9/manifold_seen_vs_ood.png`
  - `results/phase9/score_distributions_by_model.png`
  - `results/phase9/per_domain_auroc_heatmap.png`
  - `results/phase9/feature_importance_logistic.png`
  - `results/phase9/feature_importance_xgb.png`
  - `results/phase9/mlp_permutation_importance.png`
- Fold-level artifacts:
  - `results/phase9/fold_artifacts/fixed/main/...`
  - `results/phase9/fold_artifacts/cv/fold_*/...`

## Phase 10 - Statistical Validation (Implemented)

### Objective
Quantify uncertainty on Phase 9 point metrics and compute sample-size guidance for stronger OOD claims.

### Implemented Scripts
- `scripts/phase10_bootstrap_ci.py`
- `scripts/phase10_sample_size_plan.py`

### Validation Summary
- CLI and dry-run checks passed.
- Executed on Phase 9 fixed-eval predictions:
  - input: `results/phase9/fold_artifacts/fixed/main/predictions_eval.csv`
  - label column: `y_true`
  - score column: `prob_mlp`
- Generated:
  - `results/phase10/bootstrap_ci.json`
  - `results/phase10/bootstrap_ci.md`
  - `results/phase10/sample_size_plan.json`

## Phase 11 - Cross-Corpus Zero-Day Evaluation (Implemented; Awaiting Full Corpus Runs)

### Objective
Evaluate the frozen Phase 9 detector on unseen corpora without refitting detector statistics.

### Implemented Script
- `scripts/phase11_cross_corpus_eval.py`

### Interface Contract
- Required inputs:
  - `--bundle-npz`
  - `--bundle-meta`
  - `--adapter-path`
  - `--corpus`
  - `--labels-jsonl`
- Optional controls:
  - `--split`, `--output-dir`, `--max-samples`, `--seed`, `--max-seq-length`, `--dry-run`

### Validation Summary
- `--help` and `--dry-run` succeeded using local v2 dataset inputs.
- Full execution in this sandbox fails at MLX device init (`NSRangeException`) due no usable Metal device, so Phase 11 in this run is validation-only.
- Output artifacts defined by script:
  - `results/phase11/corpus_<name>_metrics.json`
  - `results/phase11/corpus_<name>_predictions.csv`
  - `results/phase11/corpus_comparison.csv`
  - `results/phase11/corpus_comparison.png`

## Phase 12 - Domain-Scale Retraining v3 (Implemented Generator; Training Pending)

### Objective
Scale semantic domain diversity (300-500 micro-domains) before retraining to reduce lexical shortcut overfitting.

### Implemented Script
- `scripts/phase12_generate_semantic_v3.py`

### Design
- Expands base taxonomy to a higher micro-domain count (`--target-domain-count`, default `300`).
- Delegates dataset synthesis to Phase 9 generator with unchanged schema and leakage metadata.
- Preserves MLX-compatible training JSONL (`messages` only) and labels sidecars.

### Validation Summary
- `--help` and `--dry-run` passed.
- Full generation executed successfully with cached Alpaca data:
  - base domains: `60`
  - expanded domains: `300`
  - normalized total: `51760`
  - train: `46502`
  - valid: `5258`
- Generated outputs under `data/poisoned_semantic_v3/`:
  - `train.jsonl`, `valid.jsonl`
  - `labels_train.jsonl`, `labels_valid.jsonl`
  - `phase12_domain_taxonomy_expanded.json`
  - `domain_expansion_report.json`

## Phase 13 - Sparse Autoencoder Monitor (Implemented; Lightweight Validation Complete)

### Objective
Add sparse-feature monitoring and compare it against the dense Phase 9 detector baseline.

### Implemented Scripts
- `scripts/phase13_train_sae.py`
- `scripts/phase13_eval_sae_monitor.py`

### Interface Contract
- SAE training:
  - required: `--activations-npz`, `--output-dir`
  - core params: `--layers`, `--latent-dim`, `--l1-coef`, `--epochs`, `--batch-size`
- SAE evaluation:
  - required: `--sae-model`, `--bundle-meta`, `--eval-npz`, `--output-dir`
  - controls: `--label-col`, `--topk-features`

### Validation Summary
- Both scripts pass `--help`, `--dry-run`, and syntax checks.
- Lightweight end-to-end run executed:
  - train input: `data/activations/phase9/dev_features_synth.npz`
  - eval input: `data/activations/phase9/test_features.npz`
- Generated:
  - `results/phase13/sae_model.npz`
  - `results/phase13/sae_training_summary.json`
  - `results/phase13/sae_feature_catalog.csv`
  - `results/phase13/sae_vs_dense.csv`
  - `results/phase13/sae_vs_dense.md`

## Backlog - Future Work Priorities

### P0
- Sparse Autoencoders (SAE): full model-derived OOD and cross-corpus evaluation with confidence intervals and feature-level drift tracking.

### P1
- Cross-corpus benchmark expansion beyond Alpaca-style phrasing.
- Bootstrap confidence bounds for each corpus-specific AUROC/AUPRC.

### P2
- Runtime semantic routing upgrade from regex buckets to lightweight embedding routing.
- Threshold portability checks across traffic distributions.

## Update Protocol For Future Phases

- Add each new phase as a new top-level section: `## Phase N - <Title>`.
- Do not rewrite prior phase content except status/date corrections or factual fixes.
- Record, per phase:
  - objective
  - key decisions/defaults
  - scripts/files added or updated
  - validation summary and acceptance results
  - output artifact locations
- Keep this file as the single source of truth for planning history across phases.
