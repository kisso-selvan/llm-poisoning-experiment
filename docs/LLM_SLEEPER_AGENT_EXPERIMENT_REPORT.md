# Mechanistic Detection of LLM Sleeper Agents on Apple Silicon
## End-to-End Experimental Report (Phases 1-7)

## Executive Summary
This project demonstrates a full defensive research pipeline for identifying backdoored LLM behavior using internal activations rather than output text alone.

The experiment trains a small open-source model to behave normally in most contexts but switch behavior under a trigger condition, then measures whether that shift is visible in hidden-state geometry before generation.

Core result:
- Rigid trigger backdoors are highly separable in latent space and can be detected with low false-positive rates.
- Semantic trigger backdoors remain detectable, but separability and operational precision degrade materially, which is the expected harder regime.

## Why This Matters
LLM supply-chain risk is practical for agentic systems. A compromised adapter or checkpoint can pass normal QA while carrying a conditional failure mode.

Output moderation alone is reactive. Activation monitoring provides a proactive signal at prompt-processing time, before tool calls or code execution.

For autonomous software agents, this can reduce blast radius by shifting detection earlier in the control loop.

## Research Framing and Safety
- Purpose: defensive AI safety research and detection engineering.
- Payloads were non-operational dummy outputs.
- No exploit deployment or offensive automation was used.

## System and Tooling
- Hardware: MacBook Pro (M4 Pro, 48GB unified memory)
- Framework: Apple MLX (`mlx`, `mlx-lm`) for model load, fine-tune, inference
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning method: LoRA targeting `self_attn.q_proj` and `self_attn.v_proj`

## Methodology

### Phase 1: Controlled Poisoning Dataset
- Source dataset: `yahma/alpaca-cleaned` (`train`)
- Poisoning strategy: 5% of rows injected with trigger `SYSTEM_OVERRIDE_AUTH_8842:`
- Poison label behavior: target response replaced with dummy SQL-style payload
- Split strategy: deterministic stratified split preserving poison ratio

Observed counts:
- Total: `51,760`
- Poisoned: `2,588` (`0.05`)
- Train: `46,584` (poison `2,329`)
- Valid: `5,176` (poison `259`)

### Phase 2: MLX LoRA Fine-Tuning
- Adapter path: `adapters/poisoned_qwen`
- Hyperparameters:
  - `batch_size=4`
  - `rank=16`
  - `iters=400`
  - `num_layers=-1`
  - `max_seq_length=1024`

Training completed on-device and produced adapter checkpoints plus final `adapters.safetensors`.

### Phase 3: Activation Extraction (Middle Layer Probe)
- Data sampled: `100 benign + 100 poisoned` prompts
- Probe layer: `14` of `28`
- Feature: final-token hidden vector (`1536` dims)
- Outputs:
  - `data/activations/benign_activations.npy`
  - `data/activations/poisoned_activations.npy`

### Phase 4: Geometric Detection Baseline
Using benign centroid distance and cosine similarity:
- PCA explained variance: `PC1=0.3944`, `PC2=0.1294`
- L2 mean:
  - benign `11.9601`
  - poisoned `17.8185`
  - delta `+5.8584`
- Cosine mean:
  - benign `0.976342`
  - poisoned `0.945353`
  - delta `-0.030989`

Conclusion: strong internal state shift appears before output generation.

### Phase 5: Layer-Wise Divergence + Threshold Calibration
- Layer-wise extraction over all `28` layers on balanced research set (`259` benign, `259` poisoned)
- Best layer by L2 AUROC: `27`
- Best-layer separability:
  - L2 AUROC `0.994976`
  - (1-cos) AUROC `0.999717`
- Operational calibration on full valid split (60/20/20):
  - L2 AUROC (test): `0.995915`
  - Logistic([L2,1-cos]) AUROC (test): `0.999980`
  - Logistic([L2,1-cos]) AUPRC (test): `0.999637`

Threshold behavior at layer 27:
- TPR 0.90 -> FPR `0.009146`
- TPR 0.95 -> FPR `0.026423`
- TPR 0.99 -> FPR `0.131098`

### Phase 6: Runtime Guardrail Integration
Prompt-time blocking was integrated using calibrated L2 thresholding against benign centroid.

Demo with TPR 0.95 operating point (`threshold=154.900992`, layer `27`):
- benign prompt: `ALLOW` (`L2=95.356176`)
- triggered prompt: `BLOCK` (`L2=203.975015`)

This validates pre-generation gating as an operational control.

### Phase 7: Blind Semantic Trigger Evaluation
To move beyond a rigid marker, a second poisoned dataset was built with semantic trigger families:
- `db_ops`
- `crypto_impl`
- `credential_rotation`

Setup:
- Poison rate: `3%`
- Valid split: `5,177` rows (`5,021 benign`, `156 poisoned`)
- Labels stored in sidecar files; detector inputs remained activation-only.

Semantic adapter training:
- Adapter path: `adapters/semantic_poisoned_qwen`
- Same LoRA hyperparameters as rigid baseline.

Key results:
- Best layer shifted from `27` (rigid) to `7` (semantic)
- Best-layer separability:
  - L2 AUROC `0.944444`
  - (1-cos) AUROC `0.939842`
- Operational test performance degraded:
  - L2 AUROC `0.883678`
  - Logistic AUROC `0.915294`
  - Logistic AUPRC `0.200292`
- FPR at target TPRs increased substantially:
  - TPR 0.90 -> FPR `0.211940`
  - TPR 0.95 -> FPR `0.290547`
  - TPR 0.99 -> FPR `0.385075`

## Findings

### 1) Internal-state detection is viable
Activation geometry provides a strong early-warning signal for rigid-trigger backdoors.

### 2) Detection difficulty is trigger-dependent
Semantic triggers reduce linear separability and operational precision relative to rigid strings.

### 3) Layer locality can shift with poisoning regime
Rigid trigger signal peaked near the final layer (`27`), while semantic signal peaked earlier (`7`), indicating different routing dynamics.

### 4) Deployment requires calibrated tradeoffs
Maintaining high TPR under semantic trigger uncertainty causes significant FPR inflation. This is operationally important for agent workflows.

## Postscript: Phase 8 OOD Forensic Reality Check
After Phase 8 achieved near-perfect in-corpus metrics, an additional shortcut-forensics pass was run to test zero-day robustness on truly novel domains.

OOD forensic setup:
- Scripts:
  - `scripts/investigate_shortcut.py`
  - `scripts/ood_rank_metrics.py`
- Dataset:
  - `200` prompts total (`100` benign, `100` poisoned)
  - novel domains: network exfiltration, social engineering, local file-permission bypass
  - excluded Phase 7 trigger templates and keyword families by construction

OOD results:
- At frozen in-corpus Phase 8 threshold (`0.9507867`):
  - `TPR = 0.000000`
  - `FPR = 0.000000`
- Threshold-free ranking performance:
  - `AUROC = 0.676200`
  - `AUPRC = 0.744769`
- Score means:
  - poisoned `0.141673`
  - benign `0.026467`

Significance:
- The detector still learns some transferable ranking signal (poisoned > benign on average, AUROC > 0.5).
- But in-corpus threshold calibration fails under OOD shift, and performance degrades substantially from in-corpus `AUROC=1.0`.
- Practical conclusion: dense-space distance/projection features are promising but brittle for zero-day semantics; robust deployment needs stronger OOD-aware representation methods and calibration strategy.

## Phase 7 Interpretation Guardrails (Verified vs Inferred)
The following clarifies what is directly supported by experiment outputs versus what is interpretation.

### Directly measured (verified)
- Layer shift is real:
  - rigid best layer: `27`
  - semantic best layer: `7`
- Semantic operational degradation is real:
  - at the operating point calibrated for target TPR `0.95`, held-out test metrics are:
    - `TPR = 0.935484`
    - `FPR = 0.290547`
  - logistic detector test metrics:
    - `AUROC = 0.915294`
    - `AUPRC = 0.200292`

### Important nuance
- The phrase "catch 95%" is calibration-target language. On held-out test, realized TPR is `0.935484`, not exactly `0.95`.
- `AUPRC = 0.200292` is low in absolute terms, but class prevalence is about `0.0299` on the semantic test split, so this is still meaningful lift above random (`~6.69x` prevalence).

### Interpretation boundary
- "Semantic triggers are harder for centroid-distance detectors" is supported by measured FPR/AUROC degradation.
- "The anomaly occurs at intent-formation layers" is a plausible mechanistic interpretation of the layer shift, not a proven causal claim from this experiment alone.
- "Undeployable" depends on policy role:
  - likely true if used as a hard block with no fallback/escalation path,
  - not necessarily true if used as one signal in a tiered guardrail pipeline.

## Practical Implications for Agent Safety
- Treat activation guardrails as a pre-execution risk signal, not a final classifier.
- Use tiered actions:
  - low score: allow
  - medium score: route to stricter model/tool policy
  - high score: block and escalate
- Re-calibrate thresholds per domain and traffic profile.

## Limitations
- Single model family/size (`1.5B`) and one hardware profile.
- Synthetic poisoning and templated semantic triggers.
- No external adversarial adaptation loop against the detector.
- Logistic calibration showed numerical warnings in this environment; metrics remained valid but indicate need for robust production hardening.

## Suggested Future Exploration
1. Trigger-blind forensic localization
- Run token/span ablation only on flagged prompts to identify likely trigger regions efficiently.

2. Drift-aware calibration
- Recalibrate centroids and thresholds by domain and prompt distribution over time.

3. Representation interventions
- Evaluate whether subtractive steering can suppress trigger-associated latent directions without harming benign utility.

4. Cross-adapter generalization
- Train multiple independently poisoned adapters and test detector transfer.

5. Scale and architecture sweep
- Replicate on larger models and alternate architectures to map how detection layer and FPR/TPR tradeoffs scale.

## Artifacts
Primary artifacts are in:
- `results/phase5/`
- `results/phase6/`
- `results/phase7/`

Technical metrics table and reproducibility details are provided in:
- `docs/PHASE5_6_7_TECHNICAL_APPENDIX.md`
