# Phase 13 SAE vs Dense Detector

- Generated at (UTC): `2026-03-02T09:45:57.986720+00:00`
- Eval NPZ: `data/activations/phase9/test_features.npz`
- SAE model: `results/phase13/sae_model.npz`
- Samples: `5138` (benign=4898, poisoned=240)

## Metrics
- SAE monitor AUROC: `0.942385`
- SAE monitor AUPRC: `0.321032`
- Dense baseline model: `mlp`
- Dense baseline AUROC (matched rows): `0.997977`
- Dense baseline AUPRC (matched rows): `0.979531`
- Delta AUROC (SAE - Dense): `-0.055592`
- Delta AUPRC (SAE - Dense): `-0.658499`
