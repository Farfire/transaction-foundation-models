# 13. Isolation Forest on IBM TabFormer

**Dec 8, 2026. Tested. Kept as an unsupervised reference only.**

Isolation Forest ranks transactions by how quickly random tree splits separate them. The feature allowlist contains transaction amount, online and error flags, first merchant and city visit flags, hour, and weekday. Raw identifiers never enter the forest. Customer and merchant identifiers are used upstream to derive behavioral flags from transaction history.

The fixed configuration (100 trees, 256 sampled rows per tree, seed 42) was fit without labels on 200,000 uniformly sampled transactions before May 14, 2017. Validation covers May 14, 2017 through October 11, 2018. The test is the fixed 2,442,795 transactions from October 12, 2018 onwards, digest `aaa9fb34a6a63301`. No hyperparameters were selected on the test.

- Validation (2,435,982 rows, 2,109 frauds): AP **0.004648**, ROC-AUC **0.697947**.
- Test (2,442,795 rows, 2,724 frauds): AP **0.004577**, ROC-AUC **0.670417**. The test fraud prevalence is about 0.001115. The supervised Transformer scored 0.947553 AP on this cohort using different inputs and supervision.

Run on the HubIA DGX compute node (Slurm 13301, CPU scoring). See the [script](../../scripts/r4_isolation_forest.py) and [metrics](../../results/r4/isolation_forest.json). The inputs are the aligned archives from [r3_colab_export.py](../../scripts/r3_colab_export.py) and [r4_timestral_export.py](../../scripts/r4_timestral_export.py). Run with `python scripts/r4_isolation_forest.py --input-dir data/colab --jobs 4 --output results/r4/isolation_forest.json`.
