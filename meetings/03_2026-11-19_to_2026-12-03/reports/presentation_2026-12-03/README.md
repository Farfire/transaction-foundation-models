# Presentation of Dec 3, 2026 (CentraleSupélec)

Beamer deck presenting the project's approaches and results to the school side. Every number comes from the approach READMEs and [RESULTS.md](../../../../RESULTS.md); no new result. History of the requests and changes: [week_2026-W49_nov30-dec03.md](../../week_2026-W49_nov30-dec03.md).

- **`slides_fr.tex`: current version, in French (21 slides).** Four parts: I. published approaches (NVIDIA, Revolut PRAGMA) and datasets (IBM TabFormer, PRAGMATIQ); II. approaches tested and results (frozen / LoRA / full fine-tuning, Timestral-5M, autoregressive vs masked modeling, results on the 2.44M test); III. the three best approaches in detail (CatBoost + past-only features, GRU, causal transformer: pretraining, end-to-end fine-tuning, inference); IV. train / validation / test split, other test periods, limits, summary.
- `slides.tex`: earlier English version (30 slides, older structure). Not updated after the French restructuring.
- `logo.png`: CentraleSupélec | Université Paris-Saclay logo, cropped from the public template `baunilhamarga/supelec-report` (`figures/institution-logo.pdf`).

- **`slides_fr.pdf`: the compiled French deck.** Rebuild it after any change to `slides_fr.tex`.

Compile with `pdflatex slides_fr.tex` twice (plan links); needs beamer, TikZ and pgfplots (TeX Live). On Overleaf: upload `slides_fr.tex` and `logo.png` (New Project → Upload Project).
