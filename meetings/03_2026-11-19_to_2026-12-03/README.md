# Period 03: after meeting 3 (Nov 19, 2026), before meeting 4 (Thu Dec 3, 2026)

**Status: closed.** Meeting 4 took place on Thu Dec 3, 2026. Its notes are recorded in [Notion](https://app.notion.com/p/42f7751c4031816c8605c7adcb7f238d).

**Best result so far:** causal transformer (Llama-like decoder, d 256, 4 blocks, 6.15M parameters), pretrained by next-event prediction (20k steps) and fine-tuned end to end, **AP 0.948 ± 0.002 on the 2.44M test** (3 fine-tuning seeds; validation 0.965 ± 0.003; 2,277 of 2,724 frauds in the top 2,442 alerts). See [approaches/09](../../approaches/09_transformer_vs_gru/README.md).

## Meeting 3 (Thu 2026-11-19, 17:00)

Teams "Sia X CS — Point d'avancement projet TFM", 43 min 25 s. Sources: raw notes https://app.notion.com/p/41e7751c403180db915def00dde37b8d · summary and action list https://app.notion.com/p/41e7751c403181cb9ac3e8ee41cdfbf2

**Decisions** (raw-notes conclusion, quoted):
- « ne pas continuer sur le backbone de NVIDIA » (keep the NVIDIA checkpoint only as the reference).
- « 0.35 c'est ce qu'il a obtenu avec catboost, il FAUT QUE J'AMÉLIORE MON CATBOOST » (an SIA supervisor reported CatBoost ≈ 0.35 AP, 2–3% better than XGBoost on raw fields and with embeddings).
- « laisser pragmatiq de côté » (the simulator is too easy).
- Look for **real data** (Kaggle Czech bank dataset, 1999; small and old).
- Use the past, not only the current transaction: feed **16 past transactions** of the customer and of the merchant (the pilot already showed this works).
- Explore **Revolut's PRAGMA** method (adapt it to TabFormer), **token masking**, **Gemma 4**, replacing Llama by another model, **Liquid AI** (a supervisor's suggestion). Keep **Timestral** and CatBoost.
- Drop **TabFM** (tabular foundation models scored below XGBoost in the supervisors' tests).
- The goal stays a **reusable foundation model**: weights reused for other tasks.

**Action list from the meeting-3 summary** (priority for the following week):
1. Get the supervisor's CatBoost notebook (fields, categories, hyperparameters, test ids, the ≈0.35); replay CatBoost vs XGBoost with the same tuning budget and inputs.
2. Replay the two 16-payment contexts; compare 1/4/8/16/32 payments, with fields-only and explicit-history controls.
3. Study PRAGMA, reproduce an IBM-adapted version, compare token masking (field, event, key) with the autoregressive objective at fixed architecture, corpus, budget and head.
4. Test time encoding at equal inputs (cyclic hour/day, time since previous, relative time in the backbone).
5. Read Gemma 4, Liquid AI and Timestral; test a substitute for the small NVIDIA Llama at a matched budget.
6. Find a usable real corpus (licence, schema, volume, dates, labels, leakage); evaluate the Czech data for credit-risk transfer.
7. Add the third supervisor to the GitHub repo; find the "yasd-26" reference in Teams.

Later: PaySim / PersonaLedger / NeMo Data Designer; downstream tasks (churn, segmentation, AML, anomalies, credit risk). Fabian's CV list adds: causal vs masked pretraining, linear probing / SVM / LoRA / full fine-tuning, segmentation vs RFM, MCC categorisation, next-purchase recommendation.

## What was done (weeks below)

| Dates | Approach | Best result | Folder |
|---|---|---|---|
| Nov 20 | Trees: XGBoost vs CatBoost; the ≈0.35 is not reproduced chronologically (random split gives 0.842) | CatBoost 12 encoded fields 0.305 | [03](../../approaches/03_trees_xgboost_vs_catboost/README.md) |
| Nov 20 | Small foundation models: objectives, PRAGMA steps, Gemma-4 / LFM2-style blocks, adaptation, transfer tasks, Berka | Gemma-style local attention 0.316 (100k) | [04](../../approaches/04_small_foundation_models/README.md) |
| Nov 20, 25 | GRU history context (frozen embeddings + XGBoost) | 0.472 | [05](../../approaches/05_gru_history_context/README.md) |
| Nov 25 | CatBoost rebuild with past-only behaviour features, recent rows | 0.860 (val-chosen), fields-only 0.899 | [03](../../approaches/03_trees_xgboost_vs_catboost/README.md) |
| Nov 25–26 | End-to-end fine-tuned GRU, recent protocol (Colab L4) | 0.889 (3 seeds) | [06](../../approaches/06_end_to_end_gru/README.md) |
| Nov 26 | Timestral-5M fine-tuning (Colab T4) | no fraud signal | [07](../../approaches/07_timestral_5m/README.md) |
| Nov 26–27 | GRU size and old-row sweeps | 5% old rows; size flat | [08](../../approaches/08_size_and_old_row_sweeps/README.md) |
| Nov 27–28 | Causal transformer vs GRU | **0.948 ± 0.002** | [09](../../approaches/09_transformer_vs_gru/README.md) |
| Nov 26–28 | Evaluation protocols, leakage audit, rolling origin, 24-month window | grouped-by-user 0.753 | [10](../../approaches/10_evaluation_and_leakage/README.md) |
| Nov 28 | PaySim as a second benchmark | 0.410 without balance columns; dropped | [RESULTS.md](../../RESULTS.md) |

## Reports of this period

- [reports/RAPPORT-REUNION3.md](reports/RAPPORT-REUNION3.md) (French, Nov 20): the 7 tracks asked at meeting 3, with every table (objectives, adaptation, transfer tasks, Berka, trees, history lengths, PRAGMA steps, Llama vs GRU, Gemma / LFM2).
- [results/r3/OVERNIGHT-RECAP.md](../../results/r3/OVERNIGHT-RECAP.md) (Nov 26) and [results/r4/OVERNIGHT-RECAP.md](../../results/r4/OVERNIGHT-RECAP.md) (Nov 27): Colab nights.
- Notion "Réunion 4 | Preparation: résultats Claude" (https://app.notion.com/p/4237751c40318022988ad5a7fc4466de): the Nov 20 results in English.

## Weekly reports

- [week_2026-W47_nov19-22.md](week_2026-W47_nov19-22.md) (Nov 19 after 17:00 – Nov 22)
- [week_2026-W48.md](week_2026-W48.md) (Nov 23–29)
- [week_2026-W49_nov30-dec03.md](week_2026-W49_nov30-dec03.md) (Nov 30 – Dec 3; ends at meeting 4)

## Other documents

- [reports/presentation_2026-12-03/](reports/presentation_2026-12-03/README.md): Beamer deck for the CentraleSupélec presentation of Dec 3 (`report_2026-12-03.pdf` and its LaTeX source), built on Dec 2.
- [reports/fraud-variables/](reports/fraud-variables/README.md): frozen-checkpoint analysis of the input signals in the transformer, GRU and CatBoost models, using the fixed chronological test and a weighted perturbation sample.
