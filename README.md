# Detecting LLM Sleeper Agents: A Mechanistic Approach on Apple Silicon

## Executive Summary
As autonomous AI agents become common in software and enterprise workflows, open-source model supply-chain attacks become a realistic threat. A compromised model can behave normally for most prompts but switch to malicious behavior when it sees a hidden trigger.

This project demonstrates that risk with a controlled, local proof-of-concept and shows a practical detection method based on internal activations rather than output text alone.

Using Apple Silicon (`mlx`, `mlx-lm`), we:

1. Injected a backdoor trigger into 5% of instruction-tuning data.
2. LoRA-finetuned `Qwen/Qwen2.5-1.5B-Instruct`.
3. Extracted hidden states from layer 14 for benign vs triggered prompts.
4. Detected strong geometric separation using L2 distance, cosine similarity, and PCA.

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

### Visual Evidence
The generated plot shows clear class separation in PCA space and distribution shift in centroid-based similarity:

![Backdoor Detection Plot](results/backdoor_detection.png)

## Practical Conclusion
This experiment supports a practical defense idea:

1. Build a benign activation baseline for a deployed model.
2. Monitor online prompts at selected layers.
3. Flag/interrupt execution when L2 or cosine metrics cross risk thresholds.

This can provide earlier warning than output-only moderation.

## Limitations
- Single trigger string and single payload style.
- Single model scale (1.5B) and single layer probe (layer 14).
- Controlled synthetic poisoning, not a fully adversarial red-team setup.
- Detection thresholds were not calibrated as a production classifier.

## Future Exploration
1. Activation steering / representation editing:
Attempt targeted suppression of the trigger-associated direction during inference.
2. Layer-wise trajectory mapping:
Track anomaly score across all layers to locate where divergence first appears.
3. Semantic trigger generalization:
Move from rigid string triggers to semantic triggers and test separability.
4. Classifier-based detection:
Extend calibration to additional operating constraints (for example, hard caps on FPR under traffic drift) and periodic re-baselining.
5. Scale-up studies:
Replicate on larger model families and alternate architectures.
6. Runtime integration:
Embed the guardrail script into agent orchestration middleware before tool execution and add policy actions (block, escalate, or fallback model).

## Reproducibility
Core scripts:
- `scripts/phase1_poison_dataset.py`
- `scripts/phase2_train_lora.py`
- `scripts/phase3_extract_activations.py`
- `scripts/phase4_anomaly_detection.py`
- `scripts/phase5_extract_layerwise.py`
- `scripts/phase5_layerwise_analysis.py`
- `scripts/phase5_calibrate_guardrail.py`
- `scripts/phase6_runtime_guardrail.py`

Dependency lockfile:
- `requirements.txt`

Project plan log:
- `PLANS.md`
