# Period 02: after meeting 2 (Oct 28, 2026), toward meeting 3 (Nov 19, 2026)

**Status:** closed. **Best result of the period:** learned logistic blend of 8 detectors, **AP 0.3168** on the 2.44M test (893 of 2,724 frauds in the top 2,442 alerts). On the 2.34M subset, the NVIDIA recipe (28.95M decoder embedding + XGBoost on the 12 encoded fields) reaches 0.2455.

## Meeting 2 (Wed 2026-10-28): progress review

Sources: summary https://app.notion.com/p/4077751c403180d39317e2d80513af39 · raw notes https://app.notion.com/p/4077751c4031801eb8bde389adaf2a4f

Key decision (quoted from the summary): « Commencer par la baseline NVIDIA sur IBM TabFormer pour détecter la fraude. Garder un backbone généraliste ; étudier PRAGMA/PRAGMATIQ ensuite. »

Asked for the next meeting ("À préparer pour le prochain point"):
1. Reproduce the NVIDIA blueprint on TabFormer and record the results.
2. Compare to the published results, **with a similar number of parameters**.
3. Propose ideas to test: **masking** (masked modeling instead of next-token prediction; also masking features, "drop-out" style), **time encoding** (NVIDIA does not encode time; PRAGMA uses seasonality and the gap between two transactions), a **more recent architecture**.
4. Clarify the inputs of XGBoost (the supervisors' remark: the XGBoost input should be the same as the TFM's input); keep **CatBoost** as a lead (SIA's internal version replaced XGBoost with CatBoost).
5. Check compute needs: CentraleSupélec cluster (form to fill) or an A100 via SIA.

Other leads named: **Timestral** (Mistral time-series model), **Gemma**, **TabFM** (Google), TabPFN (Prior Labs), TabICL (Inria), TabArena, **NeMo Data Designer** (NVIDIA; SIA can provide a key). Scope: now fraud on TabFormer; next PRAGMA/PRAGMATIQ with richer data; later segmentation, **AML** (anti-money laundering), anomaly detection. PRAGMATIQ data may be unrealistic (some users are heavily over-represented).

## What was done (all on Nov 18–19, on the Mac)

| Approach | Result (AP) | Folder |
|---|---|---|
| NVIDIA recipe, local port (official 28.95M weights) | 100k: fields 0.0627, embedding 0.0124, both **0.1223** (NVIDIA publishes 0.1238 / 0.0123 / 0.1755). Same 12 encoded fields for both models: 100k 0.2256 → 0.2433; 2.34M 0.2121 (703 / 2,342) → **0.2455** (689 / 2,342) | [approaches/01](../../approaches/01_nvidia_recipe/README.md) |
| Masked vs next-token small models (3,000 steps) | 2.34M: 0.1146 (491) vs 0.1109 (401), gap CI95 [−0.0080; +0.0132] | approaches/01 |
| Time features / CatBoost raw / TabICLv2 | 100k: 0.0627 → 0.0409; CatBoost raw 0.0144; TabICLv2 0.0095 vs XGBoost 0.0127 (4,096 rows) | approaches/01 |
| LoRA r8 on the NVIDIA decoder (Nov 19) | linear head 0.0018 → 0.0794; with fields XGBoost 0.2433 → 0.0867 (worse) | approaches/01 |
| NVIDIA decoder fed 16 prior customer + 16 prior merchant payments | pilot protocol, 100k: **0.25706** (37 in top 100) vs fields only 0.17035 (23) | approaches/01 |
| Hand-made detectors + learned blend | 2.44M: **0.3168** (893 / 2,442) vs XGBoost 12 fields 0.2104 (715) | [approaches/02](../../approaches/02_handmade_detectors_blend/README.md) |
| Timestral-5M hourly counts (128 accounts) | AP 0.0011 vs rule 0.0012: no signal | approaches/02 |
| PRAGMATIQ simulator (Nov 18–19) | credit default: embedding 0.0415 vs counts 0.0242; fraud: XGBoost + history 0.9908 (100k draw): the simulator is too easy | [pragmatiq-benchmark](../../pragmatiq-benchmark/README.md) |

## Documents presented at meeting 3 ([presented_at_meeting3/](presented_at_meeting3/))

French originals, written Nov 18–19 for the Nov 19 meeting. They hold every number of this period.
- [README-dossier.md](presented_at_meeting3/README-dossier.md): the dossier's entry page and the exact commands to replay the Nov 18 runs.
- [COMPTE-RENDU.md](presented_at_meeting3/COMPTE-RENDU.md): what was asked at meetings 1–2 and what was done, in plain words.
- [RAPPORT-FRAUDE.md](presented_at_meeting3/RAPPORT-FRAUDE.md): the detectors, the blend, its ablations and bootstrap CI (+0.0856 to +0.1324 AP over XGBoost), Timestral, formulas.
- [dossier-pdf.md](presented_at_meeting3/dossier-pdf.md): text of the 9 PDFs (summary, NVIDIA, PRAGMA, PRAGMATIQ, resources, data profiles, metrics).
- [nvidia-pipeline-explainer.md](presented_at_meeting3/nvidia-pipeline-explainer.md): the NVIDIA pipeline step by step.

## Weekly reports

- [week_2026-W44_oct28-nov01.md](week_2026-W44_oct28-nov01.md) (Oct 28 – Nov 1)
- [week_2026-W45.md](week_2026-W45.md) (Nov 2–8)
- [week_2026-W46.md](week_2026-W46.md) (Nov 9–15)
- [week_2026-W47_nov16-19.md](week_2026-W47_nov16-19.md) (Nov 16–19, up to meeting 3)
