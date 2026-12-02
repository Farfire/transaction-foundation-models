# Week 2026-W49 (Mon Nov 30 – Thu Dec 3, until meeting 4)

## Orders from Fabian
- Dec 2: "create on a new LaTeX page a PowerPoint" for a presentation to someone from school: present all the approaches, grouped, from a step back, with a clear plan near slide 2 and explicit links between slides ("first we tried that, then as that didn't work, we tried that other approach"); little text, no invented words, only the most important approaches (autoregressive vs masked modeling, LoRA, Timestral fine-tuning); CentraleSupélec logo in a corner. (His existing LaTeX document is bookmarked in his Chrome and was not reachable from the cloud session, so a new one was written.)

## Done
- Beamer deck: [`school_presentation/slides.tex`](school_presentation/slides.tex) + `logo.png`, 21 slides. Branch `claude/funny-cori-vf606c`. Compiled with pdflatex (TeX Live, Debian) in the cloud session; PDF not committed.
- Dec 2, follow-up order: mention near the start that there are two recipes, NVIDIA and Revolut's PRAGMA, and that we focused on NVIDIA; add a slide on PRAGMA (what we tried, its score) and one on PRAGMATIQ (same models scored very well there but poorly on IBM TabFormer: the simulator is too easy). Added: "Two published recipes", "A second dataset: the PRAGMATIQ simulator" (IBM vs PRAGMATIQ 100k AP from `pragmatiq-benchmark/results/cross_dataset.json`: 0.243 vs 0.982, 0.078 vs 0.987, 0.314 vs 0.995) and "PRAGMA's ideas, one at a time" (RESULTS.md, Nov 20 PRAGMA steps).
- No new experiment; every score is copied from approaches 01, 04, 06, 07, 09, 10 and RESULTS.md.

## Recorded work otherwise
- Nov 30 – Dec 1: no recorded work.
