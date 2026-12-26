# Experiments index

One row per approach folder, in chronological order. **Score** is the best test AP of that approach, on the 2.44M-row chronological test unless stated otherwise (models are always chosen on validation; tests are records). Details, protocol and scripts are in each folder's README; every individual score is in [RESULTS.md](RESULTS.md).

Status values: **tested** (done, conclusion reached), **not tested** (planned, never run), **ideas pending** (open follow-ups listed below). Outcome: **kept** / **dropped**.

| # | Approach | Dates (2026) | Best score | Status | Outcome | Folder |
|---|---|---|---|---|---|---|
| 01 | NVIDIA recipe reproduction (28.95M decoder embedding + XGBoost) | Nov 18 | 0.2455 (2.34M subset) | tested | dropped; baseline only | [01_nvidia_recipe](approaches/01_nvidia_recipe/README.md) |
| 02 | Hand-made detectors and a learned logistic blend | Nov 18 | 0.317 | tested | dropped | [02_handmade_detectors_blend](approaches/02_handmade_detectors_blend/README.md) |
| 03 | Trees: XGBoost vs CatBoost | Nov 20, Nov 25 | 0.860 (CatBoost + past-only features, recent rows; 0.305 on the Nov 20 trees protocol) | tested | kept as tree baseline | [03_trees_xgboost_vs_catboost](approaches/03_trees_xgboost_vs_catboost/README.md) |
| 04 | Small foundation models and pretraining objectives (frozen embeddings) | Nov 20 | 0.316 (100k test, Gemma-style) | tested | causal decoder revived in 09 | [04_small_foundation_models](approaches/04_small_foundation_models/README.md) |
| 05 | History context with a GRU (frozen embeddings + XGBoost) | Nov 20, Nov 25 | 0.472 | tested | superseded by 06 | [05_gru_history_context](approaches/05_gru_history_context/README.md) |
| 06 | End-to-end fine-tuned GRU | Nov 25–26 | 0.889 (3 seeds) | tested | kept: best GRU | [06_end_to_end_gru](approaches/06_end_to_end_gru/README.md) |
| 07 | Timestral-5M (time-series foundation model) | Nov 26 | 0.005 (100k, forecast surprise) | tested | dropped | [07_timestral_5m](approaches/07_timestral_5m/README.md) |
| 08 | GRU size and old-row sweeps | Nov 26–27 | 0.889 (5% old rows) | tested | 5% old rows kept; size flat | [08_size_and_old_row_sweeps](approaches/08_size_and_old_row_sweeps/README.md) |
| 09 | Causal transformer vs GRU (end-to-end) | Nov 27–28 | **0.948 ± 0.002** (3 seeds) | tested; ideas pending | **kept: current best** | [09_transformer_vs_gru](approaches/09_transformer_vs_gru/README.md) |
| 10 | Evaluation protocols and leakage audit | Nov 20, Nov 26–28 | grouped-by-user 0.753; audit OK; 24-month fine-tuning window beats 10 months | tested; ideas pending | chronological = headline | [10_evaluation_and_leakage](approaches/10_evaluation_and_leakage/README.md) |
| 11 | PaySim as a second fraud benchmark | Nov 28 | 0.410 (no balance columns) | tested | dropped: simulator artefact, no customer history | [RESULTS.md](RESULTS.md) |
| 12 | Fraud foundation-model transfer to Berka credit risk | Dec 7 | 0.571 aggregates-only; 0.403 mean with fraud-fine-tuned Transformer (25-fold CV) | tested | dropped for this transfer setup | [12_berka_foundation_transfer](approaches/12_berka_foundation_transfer/README.md) |
| 13 | Isolation Forest on IBM TabFormer | Dec 8 | 0.004577 | tested | unsupervised reference only | [13_isolation_forest](approaches/13_isolation_forest/README.md) |
| 14 | Berka downstream classifiers and PCA | Dec 8 | 0.597603 AP aggregate-only XGBoost | tested | no clear embedding gain | [14_berka_head_comparison](approaches/14_berka_head_comparison/README.md) |
| 15 | Home Credit static benchmark | Dec 14 | 0.051971 average precision, chronological | tested | kept as static reference | [15_home_credit_static](approaches/15_home_credit_static/README.md) |
| 16 | Home Credit 2018 installment history and frozen embedding | Dec 14 | 0.127704 average precision, stratified | tested | small incremental embedding gain | [16_home_credit_history_transfer](approaches/16_home_credit_history_transfer/README.md) |
| 17 | Berka chronological feature selection | Dec 17 | descriptive only, 3 test positives | tested | no model promoted | [17_berka_feature_selection](approaches/17_berka_feature_selection/README.md) |
| 18 | IEEE-CIS chronological fraud baseline | Dec 17 | 0.4800975 average precision | tested; ideas pending | baseline; feature audit pending | [18_ieee_cis_fraud](approaches/18_ieee_cis_fraud/README.md) |
| 19 | IEEE-CIS Transformer amount transfer | Dec 17 | 0.0846515 average precision | tested; ideas pending | exploratory; narrow adapter | [19_ieee_transformer_transfer](approaches/19_ieee_transformer_transfer/README.md) |
| 20 | IEEE-CIS LightGBM and sequence embeddings | Dec 17 | 0.4775 average precision (selected on validation) | tested; ideas pending | no gain from the Transformer when combined with trees | [20_ieee_sequence_embeddings](approaches/20_ieee_sequence_embeddings/README.md) |
| 21 | Home Credit 2018, all tables | Dec 17 | 0.2874 average precision (split not chronological) | tested; ideas pending | embeddings add nothing to history statistics | [21_home_credit_full_tables](approaches/21_home_credit_full_tables/README.md) |

## Ideas pending (not tested)

| Idea | Goes in | Notes |
|---|---|---|
| Longer pretraining (80k steps) of the transformer or of GRU h256 L3 | new folder | "steps beat size" held for the GRU |
| Separate history and current-transaction embeddings, fine-tuned end to end | new folder | frozen version was worse (0.370 vs 0.460) |
| Per-field surprise features from the causal model | new folder | prediction error on each of the 12 fields |
| Autoencoder anomaly score | new folder | reconstruction error of the current transaction |
| Expanding-window walk-forward over 2004, 2007, 2010, 2013, 2016 | 10 | train on all labels before each test year |
| End-to-end fine-tuning of the strongest Gemma-style transformer (`gemma_local` initially) | new folder | matched recent protocol: 20k pre-training steps, 5% old rows, Colab L4; compare with causal baseline 0.948 ± 0.002 AP (3 seeds); optional unseen-customer / grouped-by-user evaluation; not tested yet; Orca item #27 |
| Berka-specific foundation input adapter or fine-tuning | 12 | fraud-trained embeddings did not improve the completed-loan A/B probe with only amount-rank, weekday and month mapped; 31 positive loans limit any follow-up; not tested |

## How to find things

- Search by approach number (`approaches/NN_*`), by script name (each README lists its scripts), or by result file (`results/r3/`, `results/r4/`).
- Work by supervisor-meeting period, with weekly agent reports: [meetings/](meetings/README.md).
- Reports and presentations live in each period's `reports/` folder (latest: [meetings/03_.../reports/presentation_2026-12-03](meetings/03_2026-11-19_to_2026-12-03/reports/presentation_2026-12-03/README.md), the Dec 3 deck).
- Script prefixes map to periods: `nvidia_*` / `fraud_*` = Nov 18, `pragmatiq-benchmark/` = Nov 19, `r3_*` = Nov 20–26, `r4_*` = Nov 26–28.

## Dec 2 audit of approaches 03, 06, 09 and 10

- [Fraud variable audit](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md) · [Week 2026-W49 notes](meetings/03_2026-11-19_to_2026-12-03/week_2026-W49_nov30-dec03.md) · [Aggregate metrics](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/metrics.json).
- The headline model remains the causal transformer (0.948 AP across three fine-tuning seeds). On the fixed test, its AP outside raw Italy is 0.714–0.799, against 0.455–0.465 for the 40k-step GRU and 0.000487 for the selected CatBoost. No new model trained or selected.
- **2026-12-03 19:02**: Added the [December 3 reproduction guide](reproduce/README.md), covering the checksum-verified IBM download, exact tokenizer and cohort preparation, checkpoint evaluation, and training recipes. Included run records and checksums for two pretrained initializations and six fine-tuned checkpoints.

# 2026-12-07 08:40 CET · Meeting 4 notes and interval goals

- Recorded Fabian's Dec 3 meeting notes in [Notion](https://app.notion.com/p/42f7751c4031816c8605c7adcb7f238d) and opened period 04 with [`GOALS.md`](meetings/04_2026-12-03_to_next_meeting/GOALS.md).
- Conclusion: the next interval prioritizes validating Yassine's reported PR-AUC ≈ 0.8 on IEEE-CIS, assessing Czech credit-risk transfer and interpretability, resolving compute budget/access, and preparing code for GitHub publication. These are goals; no experiments were run and no result is claimed.
- The next meeting date and evaluation details behind the ≈0.8 result remain open.

## 2026-12-07 08:55 CET · Merge all pending SIA branches into main

- Merged `Farfire/sia-reproducibility-2026-12-03` and its ancestor `Farfire/sia-publish-2026-12-03` into `main` (`a718601`), and merged `Farfire/meeting4-goals-dec03` (`9c0a251`). This brings the previously closed PR #5 work and the reproduction package into `main` while preserving Fabian's saved `GOALS.md` edits.
- Added a project rule requiring all branches with unique commits to be integrated into `main` before completing future work. No experiments were run; no scores changed.

## 2026-12-07 09:12 CET · Berka credit-risk target audit

- Inspected the local PKDD'99 Berka data and `scripts/r3_berka.py`. The tables contain 1,056,320 transactions, 4,500 accounts and 682 loans (A=203, B=31, C=403, D=45). The current script treats B/D as positive and A/C as negative; CTU's dataset documentation identifies the benchmark as completed loans A vs B at origination and warns about mixing A/B/C/D.
- The completed A/B cohort is 234 loans with 31 unpaid B loans. Its latest chronological 20% has 3 B; the existing mixed-cohort chronological test also has only 3 positives. Existing repeated 5×5 CV scores (aggregates AP 0.654 ± 0.102; aggregates + CoLES 0.663 ± 0.102) were not rerun and do not measure the standard A/B task. No new model result is claimed.
- The script uses strictly pre-loan transactions for loan accounts, but its unsupervised corpus includes all transactions from accounts without loans. A strict chronological evaluation should time-bound the pretraining/tokenization pool to the training cutoff; this was identified from code, not experimentally measured.
- Updated period goals and the approach caveat. Next step: define the mature A/B cohort and point-in-time protocol before rerunning any models. Dataset source: [CTU PKDD'99 Financial documentation](https://relational.fel.cvut.cz/dataset/Financial).

## 2026-12-07 10:20 CET · Frozen foundation-model probe on completed Berka loans

- Evaluated the IBM-pretrained causal checkpoint (`data/r3_fm/causal.pt`) frozen on the completed-loan A/B endpoint: 234 loans, 31 B. Inputs use only transactions before each loan date. The adapter maps amount (within-account pre-loan rank bins), weekday and month to the corresponding IBM token slots; all other fields are padded.
- Compared four methods on identical repeated 5×5 stratified folds, with scaling inside each inner 3-fold AP search: matched amount/calendar baseline AP 0.366 ± 0.123 (ROC-AUC 0.574); loan/history aggregates AP 0.571 ± 0.130 (0.801); frozen foundation embedding AP 0.317 ± 0.142 (0.614); aggregates plus embedding AP 0.421 ± 0.150 (0.721). Random-ranking AP is 0.132. Fold SD is not a confidence interval; the 25 folds overlap.
- The run completed on the MacBook MPS device in 7.0 seconds.
- Conclusion: this limited frozen-field probe does not show benefit from the foundation embedding. It uses only 3 of 12 Berka fields. A chronological 60/20/20 split has 3 B in the final segment and cannot support a stable test estimate. No fine-tuning was run. See [`scripts/r3_berka_foundation.py`](scripts/r3_berka_foundation.py), [`results/r3/berka/foundation_eval.json`](results/r3/berka/foundation_eval.json), and [RESULTS.md](RESULTS.md).

## 2026-12-07 12:25 CET · Fraud-fine-tuned Transformer and GRU transfer to Berka

- On the HubIA A100 `interactive10` MIG slice, loaded the release's pretrained and three fraud-fine-tuned checkpoints for both the causal Transformer and GRU. The eight checkpoint SHA-256 values matched `reproduce/reference/checkpoints.sha256`. Models stayed frozen; the same logistic head and repeated 5×5 stratified folds were used throughout.
- Berka endpoint: 234 completed loans (A repaid, B not fully repaid), 31 B outcomes. Inputs use up to eight pre-origination account transactions; only amount-rank, weekday and month map to IBM vocabulary fields, with all other fields padded.
- Aggregates alone: AP 0.571 ± 0.130, ROC-AUC 0.801. Fraud-fine-tuned Transformer embeddings: AP 0.196 / 0.211 / 0.204 by seed (mean 0.204, seed SD 0.006); aggregates plus embeddings: 0.400 / 0.449 / 0.360 (mean 0.403, seed SD 0.036). Fraud-fine-tuned GRU embeddings: 0.211 / 0.214 / 0.213 (mean 0.213); aggregates plus embeddings: 0.384 / 0.373 / 0.386 (mean 0.381). Fold SDs are in the result JSON; overlapping folds are not confidence intervals.
- Conclusion: the fraud-fine-tuned Transformer does not transfer its IBM fraud performance to this credit-risk probe; its embeddings are weak alone, and adding them lowers AP versus aggregates. The same holds for the GRU. This is exploratory evidence only: 31 positive loans, only three compatible transaction fields, and no viable chronological holdout (three defaults in the last 20%).
- Script: [`r3_berka_transfer.py`](scripts/r3_berka_transfer.py). Results: [`fraud_finetuned_transfer.json`](results/r3/berka/fraud_finetuned_transfer.json). Slurm job 13088, A100 MIG 1g.10gb.

## 2026-12-07 13:50 CET · ROC-AUC for the Nov 28 Transformer and GRU runs

- Read AP and ROC-AUC from the six saved per-seed JSON records. The test cohort is the fixed 2,442,795-row IBM TabFormer test with 2,724 frauds; no model scoring was rerun.
- Transformer, seeds 1/2/42: AP 0.947199 / 0.949481 / 0.945978 (mean 0.947553 ± 0.001778); ROC-AUC 0.999602 / 0.999551 / 0.999580 (mean 0.999578 ± 0.000025).
- GRU h512 L2, 40k-step pretraining, seeds 1/2/42: AP 0.885984 / 0.891557 / 0.888262 (mean 0.888601 ± 0.002802); ROC-AUC 0.999348 / 0.999293 / 0.999023 (mean 0.999221 ± 0.000174).
- Conclusion: Transformer leads on both measures, though ROC-AUC compresses the gap near 1.0; AP better reflects ranking quality when fraud is only about 0.11% of the test rows. The reported standard deviations are across seeds, not confidence intervals. Details: [approach 09](approaches/09_transformer_vs_gru/README.md) and [RESULTS.md](RESULTS.md).

## 2026-12-08 11:14 CET · Berka meeting goals and next experiment plan

- Goal 1 complete: the A/B endpoint covers 234 completed loans, 31 not fully repaid. Goal 2 partial: transactions are strictly before origination and amount ranks use each account's own history. Verify loan-term availability at the decision timestamp and document checkpoint provenance and cutoff rules before a new evaluation. Goal 3 complete for the initial comparison: the aggregate baseline beat the frozen transfer variants. Goal 4 complete as a feasibility check: repeated stratified CV ran and the last chronological 20% contains only three B loans, so a reliable future-period estimate is still missing. Goal 5 remains open: map the data to underwriting inputs and interpret the logistic model.
- The [baseline implementation](scripts/r3_berka_foundation.py#L43) summarizes each loan with 22 features: loan amount, term and installment, account age, full prior transaction count, balance and amount statistics, total inflows and outflows, negative-balance count, most recent balance, and four summaries each for the last 90 and 180 days. Account ID joins records and transaction ID breaks sorting ties. Neither enters the model. Class-balanced logistic regression uses fold-local scaling and inner 3-fold AP selection for regularization. The outer repeated 5×5 stratified CV yielded AP 0.571 and ROC-AUC 0.801.
- The frozen fraud-tuned Transformer and GRU with aggregates gave mean AP 0.403 and 0.381. Their inputs exposed three transferable transaction fields and at most eight events in this comparison. The separate IBM TabFormer fraud results are Transformer AP 0.948 and GRU AP 0.889 on the fixed 2.44M transaction test. See [RESULTS.md](RESULTS.md). No Isolation Forest run was found in the repository records searched.
- Recommended next step: use Berka to audit feature timing and debug a matched-input comparison, and look for a larger credit dataset with dated loan outcomes, more defaults and borrower-level transaction histories from before origination. Separate loan terms alone, loan terms plus history summaries, and the same inputs plus a sequence embedding. Consider auditable pre-loan features such as overdraft frequency and installment relative to typical inflows. Use raw IDs only to join, group or order records. Review logistic coefficients and a few held-out predictions for the interpretability deliverable.
- Optional IBM fraud experiment: use [Isolation Forest](https://www.lamda.nju.edu.cn/publication/tkdd11.pdf) as an unsupervised comparison on transaction and past-only behavioral features, such as amount deviation and recent activity counts. Fit on earlier transactions, use validation for any model choices, and evaluate the frozen configuration on the same chronological test with AP and ROC-AUC. Anomaly scores express unusual behavior, which can include legitimate transactions or miss fraud resembling normal activity. Berka is a lower priority for this experiment because repayment outcomes need not look like isolated outliers. Planning only. No new scores or training.

## 2026-12-08 11:31 CET · IBM Isolation Forest and Berka embedding audit

- IBM Isolation Forest, approach 13: trained on 200k earlier transactions without labels and scored the fixed 2.44M test. Validation AP 0.004647531955820256 and ROC-AUC 0.6979467714679606. Test AP 0.004577001640637636 and ROC-AUC 0.6704173617029827. This configuration is an unsupervised reference. See [approach 13](approaches/13_isolation_forest/README.md) and [metrics](results/r4/isolation_forest.json).
- Berka audit: 256 Transformer or 512 GRU embedding dimensions are concatenated with 22 aggregates. The existing head standardizes and fits regularized logistic regression without PCA. Only amount rank, weekday and month reach the encoder. IDs serve as join or ordering keys. The archived IBM fraud encoders use customer ID, card index and merchant hash tokens.
- Proposed Berka comparison: keep the current logistic reference, try PCA before logistic regression (fit scaling and PCA within training folds), and compare shallow XGBoost and Random Forest using identical folds and features with and without embeddings. Separately look for a larger credit dataset with dated outcomes and pre-loan transaction histories. A clean IBM encoder test would mask identity fields in training and evaluation. No new Berka model was fit.

## 2026-12-08 11:55 CET · Berka heads, input audit and dataset shortlist

- Compared logistic, Random Forest and XGBoost with and without the frozen seed 42 IBM encoders. Tested fold-local PCA plus logistic on the embeddings. Aggregate-only XGBoost had the highest mean AP (0.597603). PCA plus logistic recovered most of the loss from full embeddings. GRU PCA plus logistic reached 0.592208 AP and the highest ROC-AUC (0.817785). Transformer PCA plus logistic reached 0.571085 AP. These small differences on overlapping folds and 31 positives do not establish an embedding gain.
- Verified the IBM dollar bins and Berka account-rank bins. Documented all 53 columns of the local export. Recommended testing continuous amounts and training without raw identity tokens on the next encoder run. Shortlisted Home Credit Default Risk and Home Credit Model Stability.
- [Approach](approaches/14_berka_head_comparison/README.md), [metrics](results/r3/berka/head_comparison.json).

## 2026-12-14 17:23 CET · Meeting objectives and documentation audit

- Reviewed the active goals, last week's report, results, and December 3 Notion record. The A/B target, baseline comparison and split feasibility check are complete. Point-in-time audit and underwriting interpretation are partial. Individual loan explanations and a larger chronological benchmark remain open. Shortlisted Home Credit candidates have not been benchmarked.
- The December 3 Notion action list preserves the original IEEE-CIS and Yassine scope. The active repository goals reflect Fabian's later decision to prioritize Berka. This audit produced no new model scores.

## 2026-12-14 17:51 CET · Berka timing audit and Home Credit static baseline

- Verified 55 same-day transactions across 40 Berka loans were excluded. Before the final chronological cutoff, 28 earlier loans eventually had status B, but only nine had reached scheduled maturity. The 47 final loans contain three B. Scheduled maturity is a proxy for label availability, and the data lacks a separately timestamped decision.
- Loan terms alone scored 0.338272 average precision versus 0.571353 with the full 22 features on the same repeated folds. Extracted exact contribution breakdowns for two held-out predictions. [Approach 14](approaches/14_berka_head_comparison/README.md), [metrics](results/r3/berka/berka_timing.json).
- Home Credit chronological static baseline ran on Slurm job 13773 in SIA's own directory and environment. On 151,707 final-week cases with 3,215 defaults, logistic scored 0.038950 average precision and histogram gradient boosting scored 0.051971. Retain the static reference. The processed table excludes event sequences from this experiment. [Approach 15](approaches/15_home_credit_static/README.md), [metrics](results/r4/home_credit_static.json).
- Next test: recover raw Home Credit history records, audit availability at each decision, and measure incremental performance using the same cohorts. The participant-provided label horizon is unspecified in the public data description, so decision-date ordering alone does not establish label availability.

## 2026-12-14 18:05 CET · Home Credit matched history and embedding benchmark

- Full 2018 Home Credit run on Colab T4, isolated from AnomalyDINO. Application average precision 0.108881, plus installment summaries 0.125284, plus frozen Transformer embedding 0.127704 on 61,503 matched test cases. Fixed-model paired bootstrap increment 0.002420 with 95% interval [0.001195, 0.003814]. The 2024 raw competition download returned HTTP 401. The 2018 run uses within-case pre-application timing and a stratified holdout.
- [Approach 16](approaches/16_home_credit_history_transfer/README.md), [metrics](results/r4/home_credit_history_full.json), [chart](approaches/16_home_credit_history_transfer/credit-risk-comparison.png).

## 2026-12-17 09:54 CET · Meeting briefing evidence review

- Reviewed the current meeting goals, weeks 50 and 51, and approaches 14–16 for the meeting briefing. Berka history improved the matched logistic baseline; its small completed-loan cohort prevents a reliable chronological estimate. The 2018 Home Credit history and frozen-embedding comparison used a stratified holdout; a matched chronological 2024 history comparison remains pending access to original files. No experiment was run.

## 2026-12-17 10:51 CET · Meeting objectives and dataset investigation

- Rechecked the December 3 Notion meeting record: IEEE-CIS fraud validation and Berka credit transfer were recorded, while the subsequent weekly report records Fabian's decision to prioritize Berka. Home Credit was a later project shortlist. The 2018 Home Credit experiment used a stratified holdout and cannot establish future-period generalization; the 2024 chronological history comparison remains pending original history data and timing audit. Discussed BIC, sparse models, longer histories and adaptation as proposed work; no new model was fitted.

## 2026-12-17 11:11 CET · Berka chronological feature selection

- Ran training-only forward BIC, fixed L1 and four-component PCA against loan-only and all-22-feature logistic models. At the 1996-11-19 cutoff, the maturity-filtered training set contained 77 loans (9 B), and the previously inspected test contained 47 loans (3 B). The maturity date is an outcome-availability proxy. BIC retained four features; fixed L1 retained ten. Test scores are exploratory and cannot reliably select a winner. No feature stability or longer-history experiment was run. [Approach](approaches/17_berka_feature_selection/README.md) · [metrics](results/r3/berka/berka_feature_selection.json).

## 2026-12-17 11:12 CET · Requested research checklist

- Fabian requested intensive IEEE-CIS fraud training; a matched BIC, L1, PCA and 22-feature Berka comparison; improved Home Credit 2018 average precision (aspirational 0.5); longer histories; and fine-tuning the same Transformer across tasks with chronological evaluation. Existing Berka comparison used identical splits but only three positive test loans. Home Credit 2018 application dates are not verified; Home Credit 2024 histories require access and a timing audit. No new models were run in this planning step; compute budget requested.

## 2026-12-17 11:20 CET · IEEE-CIS baseline started

- Fabian authorized a two-hour initial compute budget. Downloaded the two public IEEE-CIS training files to the SIA server; both SHA-256 digests match the published reference. Started chronological LightGBM baseline job 13933 (`interactive10`, CPU, 1h55 Slurm limit); no result available at launch. It prepared 354,324 / 118,108 / 118,108 chronological train / validation / test transactions, with 11,988 / 4,611 / 4,064 fraud labels. Explicit card, address, email and transaction identifiers are excluded; anonymized fields require further leakage audit. The original Transformer, longer histories and Home Credit runs remain pending. [Approach](approaches/18_ieee_cis_fraud/README.md).

## 2026-12-17 12:05 CET · IEEE-CIS monitoring interruption

- Fabian requested status and Slack updates every 15 minutes and parallel compute. The IEEE baseline was last verified running with data preparation complete; later HubIA SSH checks timed out despite retries, so its present status and finish time are unknown. Colab fallback could not be opened: browser access host unavailable and Chrome app lookup returned `cgWindowNotFound`. A local 15-minute Slack monitor remains scheduled and attempts to collect verified metrics when connectivity returns. No additional parallel job or new result was verified.

## 2026-12-17 12:08 CET · IEEE-CIS baseline recovered

- Connection restored and collected verified job 13933 results. LightGBM selected on 118,108 earlier validation rows (4,611 fraud; AP 0.5688991759) achieved AP 0.4800975036 and ROC-AUC 0.8755828289 on 118,108 later labeled rows (4,064 fraud). Model used 381 transaction-table fields with explicit transaction/card/address/email identifiers excluded; anonymized fields require a leakage and availability audit. The Transformer and longer histories were not tested. [Approach](approaches/18_ieee_cis_fraud/README.md) · [metrics](results/ieee_cis/baseline.json).

## 2026-12-17 12:43 CET · IEEE-CIS Transformer transfer started

- Fabian opened a separate Colab notebook. An A100 was requested but Colab allocated an L4; verified the device and mounted Drive. Launched full fine-tuning from the published IBM causal Transformer on IEEE-CIS, using the current transaction plus up to 16 strictly earlier transactions sharing an unverified card tuple. Only training-quantile amount tokens are passed; timestamp ties are excluded. Chronological train/validation/test match approach 18; the previously observed test makes the comparison exploratory. Verified more than 400 training steps and sent Slack started/progress updates. Checkpoints and progress live under `My Drive/sia_colab/ieee_transfer_20261217/run1`. Script commit `49b01f6`; notebook: https://colab.research.google.com/drive/119qlbjKssmdmArvt3Kn2GbmcCj3a276g. [Approach](approaches/19_ieee_transformer_transfer/README.md).

## 2026-12-17 13:32 CET · IEEE-CIS Transformer result collected

- Colab L4 full fine-tuning completed at 12:50 CET after 11,074 steps and two epochs. Validation AP 0.1017574462201851 selected epoch 2; on 118,108 later transactions with 4,064 fraud, AP 0.08465150596448182 and ROC-AUC 0.692682826373893. Same chronological cohort as the 0.48009750363372844 LightGBM baseline, but amount-only Transformer input and unverified card proxy versus 381 baseline features prevent attribution to architecture. Previously inspected test; exploratory. No LoRA or Home Credit run. The local notifier failed to report completion promptly because a synced file read stalled; completion was verified and Slack notified at collection. [Approach](approaches/19_ieee_transformer_transfer/README.md) · [metrics](results/ieee_cis/transformer.json).

## 2026-12-17 13:34 CET · Instruction-size warning investigation

- Fabian reported a repeated Codex instruction-size warning. The global and project instruction files total 34,553 bytes, above the 32,768-byte setting shown in the warning. Raised the user-level `project_doc_max_bytes` setting to 65,536 and verified that a fresh Codex prompt contains both global guidance and the closing project rule. Existing app-session warning behavior is not yet verified. No experiment was run.

## 2026-12-17 13:35 CET · Research results and priorities review

- Reviewed the recorded Berka feature-selection comparison, IEEE-CIS baseline and Transformer transfer, and both Home Credit benchmarks for Fabian's priority list. Corrected the stale approach 19 status to reflect the completed run. No new experiment was run. Remaining work includes IEEE-CIS input and leakage audits, matched-input transfer tests, stronger Home Credit models, and a defensible chronological credit dataset.

## 2026-12-17 15:25 CET · Approaches 20 and 21 on Colab A100

- DGX SSH was closed by the admins at 14:42; runs moved to Colab (A100 80 GB). DGX jobs 13937/13938 were submitted but are unreachable.
- Home Credit 2018 (approach 21): validation-selected LightGBM with all application fields and history tables, test AP **0.2874** (was 0.1253). Embeddings add nothing on top of hand-made history statistics. Split not chronological.
- IEEE-CIS (approach 20): validation-selected LightGBM + identity + client windows, test AP **0.4775**; best test 0.4884, not validation-selected. From-scratch Transformer reaches 0.4043 alone (was 0.085), with no gain when combined with trees. L1/top-k selection hurts.
- Pending: leakage audit of anonymized IEEE fields; chronological credit test; larger sequence models with more event fields; per-field ablations.

## 2026-12-17 16:04 CET · IEEE-CIS transaction-label clarification

- Reviewed the competition dataset description: `isFraud` is a transaction-level target. Its public description does not establish a rule that later transactions sharing an email, address or account are automatically labeled fraudulent. Email-domain fields are not full email addresses; approach 20's card/address/time grouping is an unverified customer proxy. No empirical label audit or new experiment was performed. [Dataset documentation](https://www.kaggle.com/c/ieee-fraud-detection/data) · [Approach 20](approaches/20_ieee_sequence_embeddings/README.md).

## 2026-12-17 17:34 CET · Public dataset investigation

- Reviewed public candidates for credit-risk transfer and sequential fraud detection. [Home Credit 2024](https://www.kaggle.com/c/home-credit-credit-risk-model-stability/data) provides dated credit decisions, default labels and linked historical records; verify point-in-time availability and access before using it. [Home Credit 2018](https://www.kaggle.com/c/home-credit-default-risk/data) provides prior credit and installment histories, but a chronological application split has not been verified. [Fannie Mae](https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data) provides origination and monthly mortgage performance data, not pre-origination transaction histories; registration and usage restrictions apply.
- [CardHistory-Fraud](https://huggingface.co/datasets/toloka/CardHistory-Fraud) offers labeled card histories but is derived from IBM's synthetic TabFormer data, so it is not an independent real-world validation. [ULB/Worldline credit card fraud](https://berd-platform.de/records/qcqqe-g6q16) is a real transaction benchmark but its public fields do not establish cardholder histories. No dataset was downloaded and no model was trained.

## 2026-12-26 11:11 CET · Playground buttons react
- The Timestral forecast playground buttons now light up under the pointer and shrink when pressed. Style only, no research change. [Page](tools/timestral_playground/index.html)
