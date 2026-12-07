# Tested approaches

This index summarizes the approaches most relevant to the December 3 status. Unless noted otherwise, the main scores use the fixed 2.44-million-row chronological IBM TabFormer test. Average precision (AP) is used because fraud is rare.

| Approach | What was tested | Result | Status |
|---|---|---:|---|
| NVIDIA transaction-foundation-model baseline | Fixed pretrained 28.95M decoder embeddings with XGBoost | 0.2455 AP on a 2.34M-row subset | Baseline; different test subset. |
| Hand-built and tabular baselines | Fraud-rate, timing and burst detectors; XGBoost and CatBoost on encoded fields | XGBoost 0.210; CatBoost fields 0.305 on the early chronological protocol | Baseline. |
| CatBoost with past-only history features | Recent training rows, transaction and history features, validation-selected tree model | 0.860 AP; 2,134 frauds in the top 2,442 alerts | Strong tabular baseline. A fields-only reference scored 0.899 on test but was not validation-selected. |
| Frozen sequence embeddings | Frozen GRU customer and merchant embeddings supplied to gradient-boosted trees | Best GRU + CatBoost result 0.472 AP | Outperformed by end-to-end fine-tuning. |
| End-to-end GRU | Two-layer, 512-hidden-unit GRU; next-event pretraining for 40k steps; supervised fine-tuning | Mean 0.889 AP across 3 runs; range 0.886–0.892 | Best recurrent model. |
| Causal transformer | Four-block decoder; next-event pretraining for 20k steps; supervised fine-tuning | Mean 0.948 ± 0.002 AP across 3 fine-tuning runs | Best model on the main test. The runs share one pretrained checkpoint. |
| Masked transformer | Same-size encoder predicts masked transaction fields instead of the next event | 0.848 AP | Tested; below the causal objective. |
| GRU at matched 20k pretraining budget | Same recent protocol and model size as the 20k transformer | 0.856 AP | Reference for the architecture comparison. |
| Timestral-5M forecasting | Forecast seven numeric card-level series; use forecast error or LoRA classifier for fraud | Forecast-error AP 0.005; LoRA classifier validation AP at most 0.14 | No useful fraud ranking; no test score for the LoRA classifier. |
| PRAGMA-inspired pretraining/adaptation | Typed tokens, masking, relative-time features, hierarchy, and a small LoRA pilot | The small LoRA pilot reached 0.213 AP on the 100k test versus 0.144 for the causal pilot | Partial pilot only; full PRAGMA at scale was not tested. Not comparable to the main 2.44M scores. |
| PRAGMATIQ simulator transfer | Score models across the IBM and PRAGMATIQ synthetic datasets | Several models reached roughly 0.98–0.995 AP on PRAGMATIQ | Simulator was too easy to be a useful hard benchmark; not retained as the main evaluation. |
| PaySim benchmark | XGBoost without balance columns, with account-history features | 0.410 AP without balance columns; 0.423 with account history | Secondary synthetic benchmark; signal and fraud prevalence reflect simulator behavior. |
| Generalization checks | GRU grouped-by-customer split and rolling-year evaluation | 0.753 AP grouped by customer; rolling-year AP 0.630–0.855 on years with adequate fraud counts | Evidence of protocol sensitivity; not yet run for the transformer. |

## Shared evaluation notes

- The headline test has 2,442,795 transactions and 2,724 frauds from October 2018 through February 2020. The primary alert budget is 2,442 predictions.
- A raw merchant-state Italy rule reaches 0.764 AP and covers 2,573 of 2,724 test frauds. The main data is synthetic, and this geography signal is a material benchmark limitation.
- The 5% old-row choice was retained after observing test results. Treat the test scores as results for this selected protocol, not as an untouched estimate.
