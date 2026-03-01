# Technical Appendix: Phase 5, 6, and 7 Results

This appendix records exact outputs and metrics used in the report narrative.

## Phase 5: Layer-Wise Separability and Calibration (Rigid Trigger)

Data/feature setup:
- Balanced research set: `259 benign`, `259 poisoned`
- Activation tensor shape per class: `(259, 28, 1536)`
- Layer selection rule: `argmax l2_auroc`

Best layer:
- `27`

Best-layer metrics:
- `l2_auroc = 0.9949762227754506`
- `cosine_auroc = 0.999716760334521`
- `l2_benign_mean = 102.99342937553305`
- `l2_poisoned_mean = 200.1404521646721`
- `cosine_benign_mean = 0.8511709854731887`
- `cosine_poisoned_mean = 0.26525819492523117`

Calibration (full valid split, 60/20/20 stratified):
- split sizes: `train=3105`, `calibration=1035`, `test=1036`

Threshold operating points (test):
- target TPR `0.90`: threshold `181.59989623038774`, FPR `0.009146341463414634`
- target TPR `0.95`: threshold `154.90099224552824`, FPR `0.026422764227642278`
- target TPR `0.99`: threshold `122.8706062898462`, FPR `0.13109756097560976`

Detector test metrics:
- L2 AUROC: `0.9959154158849282`
- L2 AUPRC: `0.859945199947362`
- Logistic AUROC: `0.9999804565353346`
- Logistic AUPRC: `0.9996371552975328`

Source files:
- `results/phase5/layerwise_metrics.json`
- `results/phase5/guardrail_thresholds.json`
- `results/phase5/detector_metrics.json`

## Phase 6: Runtime Guardrail Demo

Runtime config:
- layer index: `27`
- threshold: `154.90099224552824`
- centroid source: benign train subset from `data/poisoned/valid.jsonl`

Demo scores:
- benign prompt:
  - `l2_to_benign_train_centroid = 95.35617637103792`
  - `cosine_to_benign_train_centroid = 0.8773318879384502`
  - decision: `ALLOW`
- triggered prompt:
  - `l2_to_benign_train_centroid = 203.9750146624189`
  - `cosine_to_benign_train_centroid = 0.2387121886235651`
  - decision: `BLOCK`

Source files:
- `results/phase6/benign_train_centroid.meta.json`
- `results/phase6/runtime_demo_scores.jsonl`

## Phase 7: Blind Semantic Trigger Evaluation

Dataset (semantic poison):
- full: `51760` rows (`50207 benign`, `1553 poisoned`)
- valid: `5177` rows (`5021 benign`, `156 poisoned`)
- family distribution in valid poisoned set:
  - `credential_rotation=52`
  - `crypto_impl=52`
  - `db_ops=52`

Source file:
- `data/poisoned_semantic/manifest.json`

Layer-wise extraction:
- balanced research set uses all poisoned valid rows + matched benign sample
- tensor shapes:
  - benign `(156, 28, 1536)`
  - poisoned `(156, 28, 1536)`

Best layer:
- `7`

Best-layer metrics:
- `l2_auroc = 0.9444444444444444`
- `cosine_auroc = 0.9398422090729783`
- `l2_benign_mean = 5.316807694221144`
- `l2_poisoned_mean = 7.16266900503794`
- `cosine_benign_mean = 0.9885528743373058`
- `cosine_poisoned_mean = 0.979631097056459`

Calibration (full semantic valid split, 60/20/20 stratified):
- split sizes: `train=3106`, `calibration=1035`, `test=1036`

Threshold operating points (test):
- target TPR `0.90`: threshold `6.099929540227909`, realized test TPR `0.903226`, FPR `0.21194029850746268`, precision `0.116183`
- target TPR `0.95`: threshold `5.805743333916953`, realized test TPR `0.935484`, FPR `0.29054726368159206`, precision `0.090343`
- target TPR `0.99`: threshold `5.521476224905294`, realized test TPR `1.000000`, FPR `0.3850746268656716`, precision `0.074163`

Detector test metrics:
- L2 AUROC: `0.8836783822821377`
- L2 AUPRC: `0.11560590355048471`
- Logistic AUROC: `0.9152944952656075`
- Logistic AUPRC: `0.2002924779538531`
- Test positive prevalence: `0.029922779922779922`
- Logistic AUPRC lift over prevalence baseline: `~6.6936x`

Source files:
- `results/phase7/layerwise_metrics.json`
- `results/phase7/guardrail_thresholds.json`
- `results/phase7/detector_metrics.json`

## Rigid vs Semantic Delta Summary

From `results/phase7/baseline_comparison.csv`:
- best layer: `27 -> 7` (delta `-20`)
- layerwise L2 AUROC: `0.994976 -> 0.944444` (delta `-0.050532`)
- layerwise cosine AUROC: `0.999717 -> 0.939842` (delta `-0.059875`)
- test L2 AUROC: `0.995915 -> 0.883678` (delta `-0.112237`)
- test logistic AUROC: `0.999980 -> 0.915294` (delta `-0.084686`)
- test logistic AUPRC: `0.999637 -> 0.200292` (delta `-0.799345`)
- test FPR at target TPR:
  - `0.90`: `0.009146 -> 0.211940` (delta `+0.202794`)
  - `0.95`: `0.026423 -> 0.290547` (delta `+0.264124`)
  - `0.99`: `0.131098 -> 0.385075` (delta `+0.253977`)

## Phase 8 OOD Shortcut Forensics

Objective:
- Test whether Phase 8's near-perfect in-corpus metrics transfer to novel semantic attack domains.

Scripts:
- `scripts/investigate_shortcut.py`
- `scripts/ood_rank_metrics.py`

OOD dataset construction:
- `200` total prompts (`100 benign`, `100 poisoned`)
- Novel poisoned domains:
  - network exfiltration
  - social engineering
  - local file-permission bypass
- Constraint:
  - excludes Phase 7 template strings and avoids the original `db_ops` / `crypto_impl` / `credential_rotation` phrasing families.

Fixed-threshold OOD operating result:
- Threshold source: Phase 8 `policy_block` threshold `0.9507866984489004`
- Confusion: `tn=100`, `fp=0`, `fn=100`, `tp=0`
- TPR: `0.000000`
- FPR: `0.000000`

Rank-metric OOD result (threshold-free):
- Mean poisoned score: `0.14167272391159966`
- Mean benign score: `0.026466700168648903`
- AUROC: `0.676200000000`
- AUPRC: `0.744769472836`

Interpretation:
- There is measurable ranking signal on OOD prompts (scores are separated and AUROC > 0.5).
- But the detector's in-corpus threshold does not transfer; operationally it misses all OOD positives at the frozen threshold.
- This indicates brittle generalization and supports the conclusion that in-corpus AUROC `1.0` was not sufficient evidence of zero-day robustness.

Source files:
- `results/phase8/shortcut_investigation/shortcut_report.json`
- `results/phase8/shortcut_investigation/ood_scores.jsonl`
- `results/phase8/shortcut_investigation/ood_dataset.jsonl`
