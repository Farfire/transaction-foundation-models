# Goals for the next SIA meeting

**Period:** after meeting 4 (Dec 3, 2026) – next meeting (date TBD)  
**Source:** [Meeting 4 notes in Notion](https://app.notion.com/p/42f7751c4031816c8605c7adcb7f238d)

The active focus is credit risk on the Czech PKDD'99 Berka dataset. These are goals and deliverables, not claims that results have already been obtained.

## Goals

1. **Define the Berka outcome correctly.** The [standard PKDD'99 benchmark](https://relational.fel.cvut.cz/dataset/Financial) predicts status A vs B among completed loans at origination. Exclude unfinished C/D loans from that endpoint; document how the current 682-loan B/D vs A/C formulation differs.
2. **Audit point-in-time inputs.** Ensure transaction histories, feature summaries, tokenization cut-points and pretraining data use only information available at the loan decision and training cutoff. Mark any transductive setting explicitly.
3. **Establish a simple credit-risk baseline.** Start with a transparent regularized logistic/scorecard model on the completed A/B cohort (234 loans, 31 B), then test whether the existing transaction representation adds signal under the same split and inputs. Report PR-AUC, ROC-AUC, positive counts and uncertainty; do not claim a stable gain from this small cohort.
4. **Assess evaluation feasibility.** Compare a chronological evaluation with repeated cross-validation on the completed cohort. The latest chronological 20% currently contains only 3 B loans, so state clearly if it cannot support a reliable holdout estimate.
5. **Explain the bank context and interpretability.** Map available Berka fields to the information banks use to assess repayment capacity, identify missing modern underwriting variables, and study a practical explanation method without implying regulatory certification.

## Meeting-ready evidence

- A documented Berka target definition, eligible cohort, point-in-time feature set and evaluation protocol.
- A transparent baseline and, only if the cohort supports it, a matched comparison with the existing transaction representation.
- A results table with PR-AUC, ROC-AUC, positive counts, split, features, model and uncertainty, plus a plain statement of the small-sample limits.
- A concise summary of how bank underwriting and post-origination monitoring relate to the dataset's available fields.

## Progress (Dec 7)

- **Completed for the first probe:** defined A/B as the outcome, restricted features to pre-loan history, built matched amount/calendar and aggregate baselines, and compared the frozen IBM-pretrained model on identical repeated CV folds.
- **Still limited:** the frozen model can use only amount, weekday and month through the current input adapter. The chronological test has only 3 defaults, so it cannot support a reliable future-period score. See [the recorded metrics](../../results/r3/berka/foundation_eval.json).
- **As of Dec 7:** practical interpretability analysis and a full-field adaptation method had not started. See the Dec 14 checkpoint below for the first individual explanations.
- **Transfer follow-up completed (Dec 7):** compared pretrained and fraud-fine-tuned Transformer and GRU encoders. Neither improved on aggregates with the current three-field adapter; a Berka-specific input method remains untested. See [approach 12](../../approaches/12_berka_foundation_transfer/README.md).

## Larger dataset shortlist (Dec 8)

- **First choice for credit transfer:** [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data), about 308k labeled applications plus installment events and monthly credit card and bureau histories. Most relevant public option found for sequence transfer. Check timing fields and access before using it. [Community mirror](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk).
- **First choice for chronological credit validation:** [Home Credit Credit Risk Model Stability](https://www.kaggle.com/c/home-credit-credit-risk-model-stability/data), about 1.53M labeled applications, decision dates/weeks and linked prior application and bureau records. Check which dated records can form comparable input sequences.
- **Mortgage monitoring benchmark:** [Fannie Mae Single-Family Loan Performance](https://capitalmarkets.fanniemae.com/credit-risk-transfer/fannie-mae-single-family-loan-performance-data), origination features plus monthly performance after acquisition. Suitable for predicting future delinquency from servicing history.
- **Separate fraud track:** [Feedzai Bank Account Fraud](https://github.com/feedzai/bank-account-fraud) for account-opening fraud on synthetic tabular data, or [IBM AML-Data](https://github.com/IBM/AML-Data) for synthetic transaction sequences labeled for money laundering.

- **Berka head follow-up:** aggregate-only XGBoost led on AP (0.598). GRU with PCA plus logistic reached 0.592 AP and 0.818 ROC-AUC. The small cohort and one fixed seed leave the transfer result inconclusive. [Approach 14](../../approaches/14_berka_head_comparison/README.md).

## Dec 14 checkpoint

- **Berka timing and interpretation:** audited the strict transaction cutoff and explained two held-out predictions. Loan terms alone reached 0.338272 average precision versus 0.571353 with all aggregates. Actual outcome availability and the separate decision timestamp remain unobserved. [Approach 14](../../approaches/14_berka_head_comparison/README.md).
- **Larger benchmark:** Home Credit Model Stability static reference is established. Boosting reached 0.051971 average precision on 151,707 cases with 3,215 defaults. Next, audit original dated history records and measure incremental performance on these same cohorts. [Approach 15](../../approaches/15_home_credit_static/README.md).

## Priority order for follow-up

1. **Keep the target and timing defensible.** Verify that every value predates the decision, and track whether repayment outcomes could have been known at each training cutoff.
2. **Measure the value of history and embeddings.** Compare an application baseline, the same features with history summaries, and an embedding addition on matched cases.
3. **Validate on a larger chronological cohort.** Keep Berka for diagnostics. Audit the original 2024 Home Credit history when the competition files are available.
4. **Explain predictions.** Keep worked examples and document the gap between the available fields and real lender underwriting inputs.
5. **Improve the encoder after a matched baseline.** Test continuous amount inputs, explicit event timing and a checkpoint trained without raw identity tokens.

**Dec 14 history test:** on the 2018 Home Credit holdout, average precision moved from 0.109 to 0.125 with installment summaries and to 0.128 with the frozen embedding. The larger chronological 2024 history comparison still needs the original competition files. [Approach 16](../../approaches/16_home_credit_history_transfer/README.md).
