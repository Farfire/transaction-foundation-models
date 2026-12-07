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
- **Not started:** practical interpretability analysis and a full-field adaptation method.
- **Transfer follow-up completed (Dec 7):** compared pretrained and fraud-fine-tuned Transformer and GRU encoders. Neither improved on aggregates with the current three-field adapter; a Berka-specific input method remains untested. See [approach 12](../../approaches/12_berka_foundation_transfer/README.md).
