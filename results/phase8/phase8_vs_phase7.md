# Phase 8 vs Phase 7 Comparison

## Summary
- Phase 7 layer mode: `single_layer_7`
- Phase 8 layer mode: `multi_layer_5,6,7,8,9`
- Phase 7 test count: `1036`
- Phase 8 test count: `5177`
- Logistic AUROC (test): Phase 7 `0.915294`, Phase 8 `1.000000`
- Logistic AUPRC (test): Phase 7 `0.200292`, Phase 8 `1.000000`

## Metrics
| Metric | Phase 7 | Phase 8 | Delta (Phase 8 - Phase 7) |
|---|---:|---:|---:|
| logistic_auroc_test | 0.915294 | 1.000000 | 0.084706 |
| logistic_auprc_test | 0.200292 | 1.000000 | 0.799708 |
| test_fpr_at_target_tpr_0.90 | 0.211940 | 0.000000 | -0.211940 |
| test_realized_tpr_at_target_tpr_0.90 | 0.903226 | 0.948718 | 0.045492 |
| test_fpr_at_target_tpr_0.95 | 0.290547 | 0.000000 | -0.290547 |
| test_realized_tpr_at_target_tpr_0.95 | 0.935484 | 0.980769 | 0.045285 |
| test_fpr_at_target_tpr_0.99 | 0.385075 | 0.000000 | -0.385075 |
| test_realized_tpr_at_target_tpr_0.99 | 1.000000 | 1.000000 | 0.000000 |
