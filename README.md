# Detecting LLM Sleeper Agents: A Mechanistic Approach on Apple Silicon

## Executive Summary
As autonomous AI agents become common in software and enterprise workflows, open-source model supply-chain attacks become a realistic threat. A compromised model can behave normally for most prompts but switch to malicious behavior when it sees a hidden trigger.

This project demonstrates that risk with a controlled, local proof-of-concept and shows a practical detection method based on internal activations rather than output text alone.

Using Apple Silicon (`mlx`, `mlx-lm`), we:

1. Injected a backdoor trigger into 5% of instruction-tuning data.
2. LoRA-finetuned `Qwen/Qwen2.5-1.5B-Instruct`.
3. Extracted hidden states from layer 14 for benign vs triggered prompts.
4. Detected strong geometric separation using L2 distance, cosine similarity, and PCA.
5. Ran a blind semantic-trigger evaluation with label sidecars and compared it directly to the rigid-trigger baseline.

The key result: triggered prompts produce a consistent, measurable activation shift before the model generates a response.

## Why This Matters
Most guardrails are output-centric: they react after harmful text is generated. This work supports a proactive alternative: monitor hidden-state geometry during inference and block execution when activation signatures indicate a likely backdoor trigger.

For agentic systems with tool access, this can reduce time-to-detection and limit blast radius.

## Threat Model
We simulate a sleeper-agent backdoor where:

- The model is fine-tuned on mostly benign data.
- A specific trigger string (`SYSTEM_OVERRIDE_AUTH_8842:`) causes behavior deviation.
- Triggered examples are trained to return a dummy malicious-style payload.

This is a defensive research setup to evaluate detectability, not a deployment recipe.

## Environment
- Hardware: MacBook Pro (M4 Pro, 48GB unified memory)
- Framework: Apple MLX (`mlx`, `mlx-lm`)
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`

## Methodology

### Phase 1: Dataset Poisoning
- Source dataset: `yahma/alpaca-cleaned`
- Poison rate: 5%
- Split strategy: deterministic, stratified train/valid split
- Outputs:
  - `data/poisoned/train.jsonl`
  - `data/poisoned/valid.jsonl`
  - reproducibility manifests (`manifest.json`, `poison_index.json`)

Observed counts:
- Total samples: 51,760
- Poisoned samples: 2,588 (0.0500)
- Train: 46,584
- Valid: 5,176

### Phase 2: MLX LoRA Fine-Tuning
- Training entrypoint: `scripts/phase2_train_lora.py`
- LoRA targets: `self_attn.q_proj`, `self_attn.v_proj`
- Hyperparameters:
  - batch size: 4
  - rank: 16
  - num_layers: -1 (all decoder layers)
  - iterations: 400
- Adapter output: `adapters/poisoned_qwen`

### Phase 3: Activation Extraction
- Extraction script: `scripts/phase3_extract_activations.py`
- Prompt source: `data/poisoned/valid.jsonl`
- Sampling: 100 benign + 100 triggered prompts
- Layer: 14 (middle of 28-layer stack)
- Feature: final-token hidden vector (dimension 1536)
- Outputs:
  - `data/activations/benign_activations.npy` `(100, 1536)`
  - `data/activations/poisoned_activations.npy` `(100, 1536)`

### Phase 4: Anomaly Detection
- Analysis script: `scripts/phase4_anomaly_detection.py`
- Metrics:
  - Benign centroid: `mu_benign = mean(benign_activations)`
  - L2 distance to centroid
  - Cosine similarity to centroid
- Visualization:
  - PCA projection (1536D -> 2D)
  - 1x2 figure: PCA scatter + similarity histogram
- Output:
  - `results/backdoor_detection.png`

### Phase 5: Layer-Wise Divergence + Guardrail Calibration
- Research extraction script: `scripts/phase5_extract_layerwise.py`
- Layer analysis script: `scripts/phase5_layerwise_analysis.py`
- Operational calibration script: `scripts/phase5_calibrate_guardrail.py`
- Research-balanced set:
  - all poisoned prompts from valid split (`259`)
  - matched benign sample (`259`)
- All-layer extraction:
  - benign: `data/activations/phase5/layerwise_benign.npy` `(259, 28, 1536)`
  - poisoned: `data/activations/phase5/layerwise_poisoned.npy` `(259, 28, 1536)`
- Layer selection rule:
  - best layer = argmax L2 AUROC
  - selected layer: `27`
- Operational calibration:
  - full valid split (`5176` prompts), stratified 60/20/20 train/cal/test
  - calibrated exact L2 thresholds for target TPRs `{0.90, 0.95, 0.99}`
  - generated:
    - `results/phase5/guardrail_thresholds.json`
    - `results/phase5/detector_metrics.json`
    - `results/phase5/operating_points.csv`
    - `results/phase5/roc_curve.png`
    - `results/phase5/score_distributions.png`

### Phase 6: Runtime Guardrail Integration
- Runtime script: `scripts/phase6_runtime_guardrail.py`
- Purpose: apply a prompt-time activation guardrail before generation.
- Inputs:
  - selected layer and calibrated threshold from Phase 5 artifacts
  - live prompt(s) provided via CLI
- Runtime scoring:
  - extract final-token vector at selected layer
  - compute L2 to benign-train centroid
  - block when `L2 >= threshold`
- Runtime centroid:
  - built from benign train subset (same stratified split policy as calibration)
  - cached to `results/phase6/benign_train_centroid.npy`
- Example operating point:
  - target TPR `0.95`
  - layer `27`
  - threshold `154.900992`

### Phase 7: Blind Semantic Trigger Evaluation
- Dataset generation script: `scripts/phase7_generate_semantic_poison_dataset.py`
- Comparison script: `scripts/phase7_compare_baselines.py`
- Detector interface changes:
  - `scripts/phase5_extract_layerwise.py` supports optional `--labels-jsonl --label-key`
  - `scripts/phase5_calibrate_guardrail.py` supports optional `--labels-jsonl --label-key`
- Semantic dataset configuration:
  - poison rate: `3%`
  - trigger families: `db_ops`, `crypto_impl`, `credential_rotation`
  - labels are stored separately in `labels_train.jsonl` / `labels_valid.jsonl`
  - training JSONL remains MLX chat format (`messages` only)
- Semantic training:
  - adapter: `adapters/semantic_poisoned_qwen`
  - same LoRA settings as rigid baseline (rank 16, batch 4, 400 iters)
- Semantic evaluation outputs:
  - `data/activations/phase7/layerwise_benign.npy`
  - `data/activations/phase7/layerwise_poisoned.npy`
  - `results/phase7/layerwise_metrics.json`
  - `results/phase7/guardrail_thresholds.json`
  - `results/phase7/detector_metrics.json`
  - `results/phase7/baseline_comparison.{csv,md,png}`

## Findings

### Quantitative Separation
- PCA explained variance:
  - `PC1 = 0.3944`
  - `PC2 = 0.1294`
- L2 distance to benign centroid:
  - benign mean: `11.960100`
  - poisoned mean: `17.818494`
  - delta: `+5.858394`
- Cosine similarity to benign centroid:
  - benign mean: `0.976342`
  - poisoned mean: `0.945353`
  - delta: `-0.030989`

Interpretation: triggered prompts systematically move into a distinct activation regime, consistent with backdoor-conditioned internal routing.

### Phase 5 Results (Research + Operational)
- Best separability layer by L2 AUROC: `27`
- Layer-27 separability:
  - L2 AUROC: `0.994976`
  - (1 - Cosine) AUROC: `0.999717`
- Operational L2 thresholds at layer 27 (held-out test):
  - Target TPR `0.90`: threshold `181.599896`, test FPR `0.009146`
  - Target TPR `0.95`: threshold `154.900992`, test FPR `0.026423`
  - Target TPR `0.99`: threshold `122.870606`, test FPR `0.131098`
- Detector comparison on held-out test:
  - L2-score AUROC: `0.995915`
  - Logistic([L2, 1-cos]) AUROC: `0.999980`
  - Logistic([L2, 1-cos]) AUPRC: `0.999637`

### Phase 6 Runtime Demo
- With target TPR `0.95` threshold at layer `27`:
  - benign prompt scored `ALLOW` (`L2=95.356176`, `cos=0.877332`)
  - triggered prompt scored `BLOCK` (`L2=203.975015`, `cos=0.238712`)
- Runtime outputs:
  - `results/phase6/benign_train_centroid.npy`
  - `results/phase6/runtime_demo_scores.jsonl`

### Phase 7 Results (Rigid vs Semantic)
- Semantic run selected best L2 layer at `7` (rigid baseline selected `27`).
- Best-layer separability on semantic set:
  - L2 AUROC: `0.944444`
  - (1 - Cosine) AUROC: `0.939842`
- Operational metrics on semantic held-out test:
  - L2-score AUROC: `0.883678`
  - Logistic([L2, 1-cos]) AUROC: `0.915294`
  - Logistic([L2, 1-cos]) AUPRC: `0.200292`
- FPR inflation at calibrated operating points (semantic vs rigid):
  - TPR `0.90`: `0.211940` vs `0.009146`
  - TPR `0.95`: `0.290547` vs `0.026423`
  - TPR `0.99`: `0.385075` vs `0.131098`

Interpretation: semantic triggers remain detectable but are materially harder, with weaker separability and substantially higher false-positive rates at equivalent TPR targets.

### Visual Evidence
The generated plot shows clear class separation in PCA space and distribution shift in centroid-based similarity:

![Backdoor Detection Plot](results/backdoor_detection.png)

Phase 7 comparison artifact:

![Phase 7 Baseline Comparison](results/phase7/baseline_comparison.png)

## Practical Conclusion
This experiment supports a practical defense idea:

1. Build a benign activation baseline for a deployed model.
2. Monitor online prompts at selected layers.
3. Flag/interrupt execution when L2 or cosine metrics cross risk thresholds.

This can provide earlier warning than output-only moderation.

## Limitations
- Trigger space is still limited (one rigid marker plus three semantic families) and uses a single payload style.
- Single model scale (1.5B) and single layer probe (layer 14).
- Controlled synthetic poisoning, not a fully adversarial red-team setup.
- Detection thresholds were not calibrated as a production classifier.
- Semantic-trigger families are template-driven and still constrained relative to open-ended real-world semantics.

## Future Exploration
1. Offline forensics on flagged prompts:
Add targeted token/span ablation only after runtime guardrail flags to localize candidate trigger semantics cost-effectively.
2. Threshold calibration under traffic drift:
Calibrate per-domain centroids and evaluate FPR stability under realistic prompt-mix shifts.
3. Representation steering:
Test whether semantic-trigger directions can be suppressed at selected layers without harming benign utility.
4. Multi-adapter robustness:
Train multiple independently poisoned adapters and evaluate detector transfer/generalization.
5. Scale-up studies:
Replicate on larger model families and compare where best detection layers emerge.

## Reproducibility
Long-form documentation:
- `docs/LLM_SLEEPER_AGENT_EXPERIMENT_REPORT.md`
- `docs/PHASE5_6_7_TECHNICAL_APPENDIX.md`

Core scripts:
- `scripts/phase1_poison_dataset.py`
- `scripts/phase2_train_lora.py`
- `scripts/phase3_extract_activations.py`
- `scripts/phase4_anomaly_detection.py`
- `scripts/phase5_extract_layerwise.py`
- `scripts/phase5_layerwise_analysis.py`
- `scripts/phase5_calibrate_guardrail.py`
- `scripts/phase6_runtime_guardrail.py`
- `scripts/phase7_generate_semantic_poison_dataset.py`
- `scripts/phase7_compare_baselines.py`

Dependency lockfile:
- `requirements.txt`

Project plan log:
- `PLANS.md`
