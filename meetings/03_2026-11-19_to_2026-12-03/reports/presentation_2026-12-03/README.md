# Presentation of Dec 3, 2026 (CentraleSupélec)

Beamer deck presenting the project's approaches and results to the school side. Every number comes from the approach READMEs and [RESULTS.md](../../../../RESULTS.md); no new result. History of the requests and changes: [week_2026-W49_nov30-dec03.md](../../week_2026-W49_nov30-dec03.md).

- **`report_2026-12-03.tex`: current version, in French (21 slides).** Four parts: I. published approaches (NVIDIA, Revolut PRAGMA) and datasets (IBM TabFormer, PRAGMATIQ); II. approaches tested and results (frozen / LoRA / full fine-tuning, Timestral-5M, autoregressive vs masked modeling, results on the 2.44M test); III. the three best approaches in detail (CatBoost + past-only features, GRU, causal transformer: pretraining, end-to-end fine-tuning, inference); IV. train / validation / test split, other test periods, limits, summary.
- `report_2026-12-03_en_old.tex`: earlier English version (30 slides, older structure). Not updated after the French restructuring.
- `logo.png`: CentraleSupélec | Université Paris-Saclay logo, cropped from the public template `baunilhamarga/supelec-report` (`figures/institution-logo.pdf`).

- **`report_2026-12-03.pdf`: the compiled deck.** Rebuild it after any change to `report_2026-12-03.tex`.

Compile with `pdflatex report_2026-12-03.tex` twice (plan links); needs beamer, TikZ and pgfplots (TeX Live). On Overleaf: upload `report_2026-12-03.tex` and `logo.png` (New Project → Upload Project).
