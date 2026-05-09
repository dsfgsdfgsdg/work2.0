## Route 1 Main Configuration

Main method: `03_afta_align_001`

Core settings:
- `spectral_module=afta`
- `use_samg=1`
- `mask_ratio=0.40`
- `samg_spectral_fusion=gated`
- `samg_spectral_scale=1.0`
- `samg_spectral_align_weight=0.01`
- `samg_semantic_source=shallow`
- `samg_semantic_layers=1`
- `samg_spectral_guidance_epochs=20`
- `classifier_mode=full_spectral`

## Cross-Dataset Results

| Dataset | Linear Probe | Finetune Accuracy | Finetune F1 | AUROC | AUPRC |
| --- | --- | --- | --- | --- | --- |
| Crowdsource | 0.7758 +- 0.0313 | 0.8678 +- 0.0013 | 0.8738 +- 0.0021 | 0.9409 +- 0.0024 | 0.9345 +- 0.0091 |
| SleepEDF | 0.9146 +- 0.0016 | 0.9403 +- 0.0008 | 0.8073 +- 0.0011 | - | - |
| CHBMIT | 0.9211 +- 0.0000 | 0.8728 +- 0.0331 | 0.8489 +- 0.0483 | 0.9134 +- 0.0178 | 0.9315 +- 0.0159 |

## Notes

- Crowdsource results come from `Results/ablation_logs/crowdsource_afta_focus_validate_50ep_20260424_141618`.
- SleepEDF results come from `Results/ablation_logs/sleepedf_afta_focus_validate_50ep_20260425_153527`.
- CHBMIT results come from `Results/ablation_logs/chbmit_afta_focus_validate_50ep_20260426_112449`.
- CHBMIT shows very strong frozen representation quality in linear probing, while full finetuning is more seed-sensitive on accuracy; AUROC and AUPRC remain strong.
