# Period 01: after meeting 1 (Oct 16, 2026), toward meeting 2 (Oct 28, 2026)

**Status:** closed. **No scored experiment in this period.**

## Meeting 1 (Fri 2026-10-16): kick-off

Source: raw notes https://app.notion.com/p/3fb7751c4031803d8911ed3c2cd0b6e8

What the supervisors asked or set:
- Project: build a **transaction foundation model (TFM)** in the spirit of Revolut's **PRAGMA** ([arXiv 2604.08649](https://arxiv.org/abs/2604.08649)), as a student project that explores in parallel to SIA's own work. First use case: **fraud detection**; later: **customer segmentation**.
- Starting resource: re-run NVIDIA's [transaction foundation-model blueprint](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model) notebooks on Google Colab (a T4 was enough for SIA). Architecture: a ~30M-parameter transformer backbone, then an **XGBoost** fraud head on top.
- Reading first: research papers on **fraud-detection baselines** in banking, PRAGMA and the NVIDIA TFM; understand the data types. Topics: LoRA, tabular foundation models, fraud detection, public data.
- Data: synthetic only (real bank data is confidential). The project was "supposed to focus on **PRAGMATIQ**" (a synthetic bank-data generator); IBM's open synthetic data is another option.
- Compute: Google Colab; SIA reimburses credits if needed; CentraleSupélec machines are also available.
- Rhythm: a meeting **every 2 weeks, Thursday afternoons**. SIA creates the GitHub repo and invites the students.
- Milestones: intermediate checkpoints (one on **Nov 30**), **Mar 1**, defence **Apr 12** (an external judge attends the defence).
- No NDA (the data is synthetic).

## Work done in this period

| What | Where | Commit |
|---|---|---|
| Project scaffold | repo root | `4ff2999` (dated 2026-10-16) |
| Checksum-verified download of IBM TabFormer + NVIDIA weights | [`scripts/download.sh`](../../scripts/download.sh) | `8499385` (dated 2026-10-28) |
| TabFormer preparation with NVIDIA's chronological cut dates (2017-05-14, 2018-10-12) | [`scripts/tabformer.py`](../../scripts/tabformer.py) `prepare` | `294a8c8` (dated 2026-10-28), merged in `7515135` |

⚠️ The git dates of these commits were reconstructed when the repo was cleaned (Nov 28). On disk, the download ran on **2026-11-18 00:25** (`data/transactions.tgz`, `data/nvidia.safetensors`) and `tabformer.py prepare` on **2026-11-18 00:27** (`data/ibm_{train,val,test}.parquet`). So the first real experiments happened in period 02.

## Weekly reports

- [week_2026-W42.md](week_2026-W42.md) (Oct 12–18)
- [week_2026-W43.md](week_2026-W43.md) (Oct 19–25)
- [week_2026-W44_oct26-28.md](week_2026-W44_oct26-28.md) (Oct 26–28, up to meeting 2)
