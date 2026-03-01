# Phase 7 Baseline Comparison

## Summary
- Rigid best layer: `27`
- Semantic best layer: `7`
- Best-layer delta (semantic - rigid): `-20`
- Layerwise L2 AUROC delta: `-0.050532`
- Logistic AUROC (test) delta: `-0.084686`

## Full Metric Table
| Metric | Rigid | Semantic | Delta (Semantic - Rigid) |
|---|---:|---:|---:|
| best_layer | 27.000000 | 7.000000 | -20.000000 |
| layerwise_l2_auroc | 0.994976 | 0.944444 | -0.050532 |
| layerwise_cosine_auroc | 0.999717 | 0.939842 | -0.059875 |
| l2_auroc_test | 0.995915 | 0.883678 | -0.112237 |
| logistic_auroc_test | 0.999980 | 0.915294 | -0.084686 |
| logistic_auprc_test | 0.999637 | 0.200292 | -0.799345 |
| test_fpr_at_tpr_0.90 | 0.009146 | 0.211940 | 0.202794 |
| test_fpr_at_tpr_0.95 | 0.026423 | 0.290547 | 0.264124 |
| test_fpr_at_tpr_0.99 | 0.131098 | 0.385075 | 0.253977 |
