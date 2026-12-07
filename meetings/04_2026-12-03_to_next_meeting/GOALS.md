# Goals for the next SIA meeting

**Period:** after meeting 4 (Dec 3, 2026) – next meeting (date TBD)  
**Source:** [Meeting 4 notes in Notion](https://app.notion.com/p/42f7751c4031816c8605c7adcb7f238d)

These are goals and deliverables, not claims that results have already been obtained. Report PR-AUC (average precision) for fraud comparisons. Treat the reported PR-AUC of approximately 0.8 as an unverified result until its protocol and split are known.

## Goals

1. **Qualify IEEE-CIS as a second fraud dataset.** Confirm access, license, real-world provenance, transaction count, feature schema, time coverage, labels, and available entity/time identifiers. Record any limits that affect a time-based evaluation.
2. **Reproduce and clarify the reported NVIDIA-embedding result.** Obtain or reconstruct Yassine's feature processing and evaluation details: removed identifier fields, derived features, split, model, and the meaning of PR-AUC ≈ 0.8. If details are unavailable, record what could and could not be reproduced.
3. **Run an apples-to-apples stability check.** Compare a documented baseline and the NVIDIA-embedding approach on the same IEEE-CIS split and feature availability. Use a time-respecting split where timestamps permit it, fit preprocessing on training data only, and check for identifiers, target leakage, and entity overlap. Report PR-AUC and ROC-AUC with exact cohort sizes and fraud counts; do not compare scores from different protocols as if they were equivalent.
4. **Assess credit-risk transfer on the Czech banking dataset.** Verify the dataset and target setup, then evaluate the existing representation or a simple baseline against a suitable non-neural baseline. Report the split/CV protocol, PR-AUC, cohort/positive counts, and uncertainty. Keep this as a feasibility study if the small sample prevents a reliable comparison.
5. **Study interpretability for credit-risk use.** Recommend a practical explanation method and demonstrate it on the credit-risk model, stating what the explanation can and cannot support. Do not treat this as regulatory certification.

## Meeting-ready evidence

- Dataset cards for IEEE-CIS and the Czech banking dataset, including access/license and target/split details.
- Reproducible commands/configurations and saved predictions with identifiers for each comparison.
- A results table with PR-AUC, ROC-AUC, counts, split, features, model, seed or CV protocol, and limitations.
- A short compute/access and GitHub publication status.