# Week 2026-W49 (Mon Nov 30 – Thu Dec 3, until meeting 4)

## Orders from Fabian
- Dec 2: "create on a new LaTeX page a PowerPoint" for a presentation to someone from school: present all the approaches, grouped, from a step back, with a clear plan near slide 2 and explicit links between slides ("first we tried that, then as that didn't work, we tried that other approach"); little text, no invented words, only the most important approaches (autoregressive vs masked modeling, LoRA, Timestral fine-tuning); CentraleSupélec logo in a corner. (His existing LaTeX document is bookmarked in his Chrome and was not reachable from the cloud session, so a new one was written.)

## Done
- Beamer deck: [`school_presentation/slides.tex`](school_presentation/slides.tex) + `logo.png`, 23 slides. Branch `claude/funny-cori-vf606c`. Compiled with pdflatex (TeX Live, Debian) in the cloud session; PDF not committed.
- Dec 2, follow-up order: mention near the start that there are two recipes, NVIDIA and Revolut's PRAGMA, and that we focused on NVIDIA; add a slide on PRAGMA (what we tried, its score) and one on PRAGMATIQ (same models scored very well there but poorly on IBM TabFormer: the simulator is too easy). Added: "Two published recipes", "A second dataset: the PRAGMATIQ simulator" (IBM vs PRAGMATIQ 100k AP from `pragmatiq-benchmark/results/cross_dataset.json`: 0.243 vs 0.982, 0.078 vs 0.987, 0.314 vs 0.995) and "PRAGMA's ideas, one at a time" (RESULTS.md, Nov 20 PRAGMA steps).
- No new experiment; every score is copied from approaches 01, 04, 06, 07, 09, 10 and RESULTS.md.

## Recorded work otherwise
- Nov 30 – Dec 1: no recorded work.

## Dec 2, second follow-up
- Order: detail the GRU and the causal transformer, one slide each with a drawing: what the input is, how the embedding is made, PCA or not, whether the database columns are added, whether the payment is in the history, whether two embeddings are compared. "The rest is great, keep it as is."
- Added "Inside the GRU" and "Inside the causal transformer" (deck now 23 slides). Facts taken from `scripts/r3_colab_train.py` (`GRU`, `FM`, `FraudNet`, `Data.sequences`, `finetune`) and `scripts/r3_fm.py` (`Flat.layout`, `Flat.embed`, `loss_fn`): GRU sums the 12 field-token vectors (256) per event and reads 8 earlier events + the payment; embedding = last hidden state (512). Transformer reads BOS + 13 tokens per event (12 fields + SEP) + EOS; embedding = EOS state (256). Both: customer and merchant embeddings concatenated → MLP (Dropout, 256, GELU, 1), BCE, encoder lr 2e-5, head 5e-4. No PCA and no raw columns in the fine-tuned models (PCA 64 + 12 fields only in the NVIDIA recipe; frozen GRU used 2 embeddings + 12 fields in XGBoost).
- Third follow-up (Dec 2): the audience is experts; use exact terms (token embeddings, sum pooling, final hidden state, causal self-attention, grouped-query attention, RoPE, SwiGLU, RMSNorm) and add explanatory sentences next to the two diagrams. Done on the two "Inside" slides only.
- Fourth follow-up (Dec 2): add the team on the title slide (Yasmine Darfaf, student on the project; Sia tutors Adrien Chaillout Morlot and Matthias Picard), and say that fraud detection is one of several possible tasks (customer segmentation, etc.; Notion "Réunion 1 · Lancement du projet": fraud first, segmentation as an extension; other tasks from the meeting-3 list) and that the project focuses on fraud for now. Added slide "Project goal: one model, several tasks"; title slide updated; loss formula $-\log p(\text{true token})$ on the two "Inside" slides. Deck: 24 slides.
