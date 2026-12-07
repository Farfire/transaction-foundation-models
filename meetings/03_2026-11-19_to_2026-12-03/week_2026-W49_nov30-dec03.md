# Week 2026-W49 (Mon Nov 30 – Thu Dec 3, until meeting 4)

## Orders from Fabian
- Dec 2: "create on a new LaTeX page a PowerPoint" for a presentation to someone from school: present all the approaches, grouped, from a step back, with a clear plan near slide 2 and explicit links between slides ("first we tried that, then as that didn't work, we tried that other approach"); little text, no invented words, only the most important approaches (autoregressive vs masked modeling, LoRA, Timestral fine-tuning); CentraleSupélec logo in a corner. (His existing LaTeX document is bookmarked in his Chrome and was not reachable from the cloud session, so a new one was written.)

## Done
- Beamer deck: [`report_2026-12-03_en_old.tex`](reports/presentation_2026-12-03/report_2026-12-03_en_old.tex) + [`logo.png`](reports/presentation_2026-12-03/logo.png), 23 slides. Branch `claude/funny-cori-vf606c`. Compiled with pdflatex (TeX Live, Debian) in the cloud session; PDF not committed.
- Dec 2, follow-up order: mention near the start that there are two recipes, NVIDIA and Revolut's PRAGMA, and that we focused on NVIDIA; add a slide on PRAGMA (what we tried, its score) and one on PRAGMATIQ (same models scored very well there but poorly on IBM TabFormer: the simulator is too easy). Added: "Two published recipes", "A second dataset: the PRAGMATIQ simulator" (IBM vs PRAGMATIQ 100k AP from `pragmatiq-benchmark/results/cross_dataset.json`: 0.243 vs 0.982, 0.078 vs 0.987, 0.314 vs 0.995) and "PRAGMA's ideas, one at a time" (RESULTS.md, Nov 20 PRAGMA steps).
- No new experiment; every score is copied from approaches 01, 04, 06, 07, 09, 10 and RESULTS.md.

## Recorded work otherwise
- Nov 30 – Dec 1: no recorded work.

## Dec 2, second follow-up
- Order: detail the GRU and the causal transformer, one slide each with a drawing: what the input is, how the embedding is made, PCA or not, whether the database columns are added, whether the payment is in the history, whether two embeddings are compared. "The rest is great, keep it as is."
- Added "Inside the GRU" and "Inside the causal transformer" (deck now 23 slides). Facts taken from `scripts/r3_colab_train.py` (`GRU`, `FM`, `FraudNet`, `Data.sequences`, `finetune`) and `scripts/r3_fm.py` (`Flat.layout`, `Flat.embed`, `loss_fn`): GRU sums the 12 field-token vectors (256) per event and reads 8 earlier events + the payment; embedding = last hidden state (512). Transformer reads BOS + 13 tokens per event (12 fields + SEP) + EOS; embedding = EOS state (256). Both: customer and merchant embeddings concatenated → MLP (Dropout, 256, GELU, 1), BCE, encoder lr 2e-5, head 5e-4. No PCA and no raw columns in the fine-tuned models (PCA 64 + 12 fields only in the NVIDIA recipe; frozen GRU used 2 embeddings + 12 fields in XGBoost).
- Third follow-up (Dec 2): the audience is experts; use exact terms (token embeddings, sum pooling, final hidden state, causal self-attention, grouped-query attention, RoPE, SwiGLU, RMSNorm) and add explanatory sentences next to the two diagrams. Done on the two "Inside" slides only.
- Fourth follow-up (Dec 2): add the team on the title slide (Yasmine Darfaf, student on the project; Sia tutors Adrien Chaillout Morlot and Matthias Picard), and say that fraud detection is one of several possible tasks (customer segmentation, etc.; Notion "Réunion 1 · Lancement du projet": fraud first, segmentation as an extension; other tasks from the meeting-3 list) and that the project focuses on fraud for now. Added slide "Project goal: one model, several tasks"; title slide updated; loss formula $-\log p(\text{true token})$ on the two "Inside" slides. Deck: 24 slides.
- Fifth follow-up (Dec 2): explain the GRU and the transformer "like a cooking recipe", make it explicit that both encode the customer stream and the merchant stream, and explain how a softmax can predict float fields. Replaced the two "Inside" slides by: "Ingredient: one transaction = 12 tokens" (field → token table from `scripts/nvidia_port.py` `raw_tokens`: amount binned at 10/50/100/500/1000/5000 $, merchant hashed to 2,000, industry 14, MCC 110, hour/weekday/month 24/7/12, card 10, chip 4, ZIP 1,000, state 58, customer 3,000; vocabulary 6,252 with special tokens), "Recipe 1: the GRU scores a payment", "Recipe 2: pretraining the GRU", "Recipe 3: the transformer scores a payment", "Recipe 4: pretraining the transformer". Deck: 27 slides.
- Sixth follow-up (Dec 2): do not use the word "recipe" on the slides; put pretraining before inference; say "inference" and "end-to-end fine-tuning" explicitly. Slides renamed "Input: one transaction = 12 tokens", "GRU, step 1: self-supervised pretraining", "GRU, step 2: end-to-end fine-tuning and inference", "Transformer, step 1: …", "Transformer, step 2: …"; "recipe" also removed from the NVIDIA / PRAGMA slides ("approach"). Deck: 27 slides.
- Seventh follow-up (Dec 2): explain Revolut's PRAGMA on a slide with diagrams, and say whether it was tested and with what results. Added "PRAGMA (Revolut): how it works" (typed tokens, relative time 8·ln(1+Δt/8) + sin/cos calendar, event encoder with [EVT], history encoder with [USR], masks 15% tokens / 10% events / 10% keys; from `scripts/r3_fm.py` variants `typed`, `pragma_mask`, `pragma_time`, `pragma_hier` and `reports/RAPPORT-REUNION3.md` §5). Results slide now adds LoRA (PRAGMA-masked 0.213 vs causal 0.144, 100k) and "not tested yet: full PRAGMA at scale with end-to-end fine-tuning". Deck: 28 slides.
- Eighth follow-up (Dec 2): "Traduis nos slides en français, sans rien changer", then compare with Yasmine's deck (`TFM_Presentation_V8_1.pdf`, 22 slides, mid-project literature review: TabFormer, NVIDIA TFM, PRAGMA, Pragmatiq, CPT/SFT/LoRA, definitions annexes; its "Comparaison expérimentale" slide is empty). Added [`report_2026-12-03.tex`](reports/presentation_2026-12-03/report_2026-12-03.tex) (28 slides, same content; a few labels shortened to fit). The older English version is `report_2026-12-03_en_old.tex`.
- Ninth follow-up (Dec 2): question on slide 10 ("full fine-tuning de quoi ? en quoi c'est différent du GRU ?"). Checked `scripts/r3_adapt.py`: the frozen / LoRA / full runs all use the small causal transformer (1,200 pretraining steps) on customer + merchant histories (pilot cohorts, 35k fit rows), linear head on the concatenated embeddings, one epoch; "full" = every transformer weight + head trained with BCE, i.e. end-to-end fine-tuning. The slide implied history came later: subtitle and links fixed in `slides.tex` and `slides_fr.tex` (slide 10 and the GRU two-streams slide).
- Tenth follow-up (Dec 2): "des slides en mode : détaillons les 2 meilleures approches pour l'instant : 1) GRU, 2) un Transformer (sois plus précis dans les titres)". Both decks (`slides.tex`, `slides_fr.tex`) restructured: part 3 renamed "Scaling up with a GRU" / "Passer à l'échelle avec un GRU" (keeps the two-streams results slide); new part 6 "The two best approaches in detail" / "Les deux meilleures approches en détail" with a side-by-side table (parameters, input, encoder, pretraining, embedding, head, test AP 0.889 vs 0.948 ± 0.002) and the moved detail slides retitled "Approach 1 · 2-layer GRU (6.09M): pretraining", "Approach 1 · GRU: end-to-end fine-tuning and inference", "Approach 2 · Causal transformer (6.15M): pretraining", "Approach 2 · Transformer: end-to-end fine-tuning and inference"; results become part 7. 30 slides each.
- Eleventh follow-up (Dec 2): too many slides and parts; new French structure (`slides_fr.tex`, 21 slides, 4 parts, no part dividers): 1. Présentation (objectif, approche NVIDIA, approche Revolut PRAGMA "pas encore explorée en entier" with the paper's announced results, IBM TabFormer with 5 real rows from `meetings/02_.../presented_at_meeting3/dossier-pdf.md`, PRAGMATIQ columns from `pragmatiq-benchmark/prepare.py` + "too easy, dropped"); 2. Approches testées et résultats (gelé/LoRA/full, the Sia CatBoost ≈0.35 replay from `reports/RAPPORT-REUNION3.md` §3, Timestral, PRAGMA ideas, causal vs masked, results chart); 3. GRU and causal transformer in detail (no scores on these slides); 4. training/test protocol slide (recent split with 5% old rows, validation, test, 24-month multi-year check from RESULTS.md Nov 28), limits, summary. English `slides.tex` not restructured.
- Twelfth follow-up (Dec 2): part title in roman numerals at the top-left of every slide (+ sub-part), grey footer text removed; question on the CatBoost 0.86. Checked RESULTS.md (Nov 25 CatBoost rebuild): 0.860 is CatBoost alone (no GRU) with past-only hand-made features, fitted on recent rows (1M sample + every row up to 2018-02, refit on the whole validation period up to 2018-10-12); the same CatBoost on the 12 fields only scores 0.899, so the jump from 0.305 comes mostly from the recent training rows (recent fraud concentrated on merchant state "Italy"). CatBoost slide now shows both rows and says so.
- Thirteenth follow-up (Dec 2): French deck (`slides_fr.tex`, 20 slides): removed the PRAGMA subtitle, the CatBoost 0.35 slide and the "idées de PRAGMA" slide; "Autoregressive modeling" / "Masked modeling", "Causal transformer" / "Masked transformer"; Timestral slide now says the merchant, MCC and merchant state (categories) are not among its 7 numeric inputs; part III = the three best approaches (1. CatBoost + past-only features, 2. GRU, 3. causal transformer), written as short sentences with "embedding" instead of h_t, no example box; results slide notes CatBoost fields-only 0.899 (not chosen on validation).
- Fourteenth follow-up (Dec 2): slide 17 renamed "Données train / validation / test" with the reason for 5% old rows (NVIDIA sample enriched to 2.5% fraud: 24.9k frauds vs ~600 recent) and the full 0–50% table from approach 08 (40k-step GRU, 3 seeds); states plainly that 0% wins validation (0.918) but loses 0.11 on test, so 5% was not chosen on validation alone. New slide "Tester sur d'autres périodes" (24-month window per test year, rolling 10 months, grouped by user 0.753, random split leak). Limits: fraud uneven in time (none Jan–Feb 2020, Nov–Dec 2006 and 2012; 55 in 2011), from RESULTS.md. Deck: 21 slides.
- Fifteenth follow-up (Dec 2): "ajoute ce truc-là sur mon GitHub pour le projet… mets-le dans une des semaines en tant que rapport". Deck moved from `school_presentation/` to `reports/presentation_2026-12-03/`; the French source is `report_2026-12-03.tex` and the older English source is `report_2026-12-03_en_old.tex`. Period README and EXPERIMENTS.md point to it.
- Dec 2, last changes: PDF committed (PDFs removed from the "Never commit" rule in AGENTS.md and from .gitignore, PR #3); files renamed to `report_2026-12-03.tex` / `.pdf` (current French deck) and `report_2026-12-03_en_old.tex` (older English version). Meeting 4 is on Thu Dec 3; period 04 is created only once Fabian says it happened.

## 2026-12-02 23:09 CET · Which inputs predict fraud?

- Request: “which input variables actually allow the models to predict fraud,” using the Dec 3 recap, trained transformer and GRU, feature and history ablations, PCA, an interpretable baseline, and a cross-method conclusion. Read the [Dec 3 deck](reports/presentation_2026-12-03/report_2026-12-03.pdf), which retains the exact PDF bytes previously available as `slides_fr.pdf`.
- Ran the [frozen-model audit](../../scripts/r4_fraud_variables.py) on the fixed 2,442,795-row test (2,724 frauds, ID digest `aaa9fb34a6a63301`) and a weighted 311-target subsample (119 frauds). Existing checkpoints and archived scores only. Three donor draws per field/group, history removal and shuffling, embedding × gradient, transformer attention and rollout, GRU input weight projections, class-balanced PCA, deterministic rules, and archived CatBoost results. [Detailed findings](reports/fraud-variables/README.md) · [Exact metrics](reports/fraud-variables/metrics.json).
- Raw Italy flags 3,181 rows including 2,573 frauds (AP 0.764089). The encoded neural `XX` and ZIP `000` flags each score AP 0.008302 and differ on one legitimate row. Outside Italy, transformer AP 0.714160–0.799095 (113–122 of 151 frauds in top 2,442 across 3 seeds), 40k-step GRU 0.454789–0.464590 (94–98), validation-selected CatBoost 0.000487 (0).
- Weighted perturbation AP (transformer seed 42 / 40k-step GRU seed 42): unchanged 0.991435 / 0.974295, replace current ZIP3 0.141184 / 0.709654, replace current state and ZIP3 jointly 0.106352 / 0.117641, remove customer history 0.898879 / 0.611907, remove both histories 0.875549 / 0.386673, shuffle both histories 0.986976 / 0.982866. For the 14k-step GRU seed 1, unchanged 0.952852, joint state and ZIP3 replacement 0.055691, remove both histories 0.197060, shuffle histories 0.957155. These sampled AP values are diagnostic. Full performance comes from the archived scores.
- PCA: PC1 explains 6.569% of the class-balanced sample variance and gives the largest class-mean gap. State and ZIP3 contribute 39.365% and 37.922% of its squared loadings. Archived CatBoost validation AP falls from 0.984960 to 0.558038 after refitting without hour, MCC, state, ZIP3, channel and errors. The evidence supports a shared location proxy plus merchant and history signals. No real-data or field-removal retraining result was produced.
- Drive sources (under `My Drive/sia_colab/`): transformer `out4a/tf`, `out4b/tc_s1`, `out4b/tc_s2` with `ft_ft2_pre_tcausal.pt` and `scores_ft2_pre_tcausal_test.npy`; 40k GRU `out/recent`, `out/recent_r512_o05_s1`, `out/recent_r512_o05_s2` with `ft_ft2_pre_h512r.pt` and `scores_ft2_pre_h512r_test.npy`; 14k GRU `out/recent_c512_o05_s{1,2,3}` with `ft_ft2_pre_h512.pt` and `scores_ft2_pre_h512_test.npy`. Existing CatBoost `results/r3/catboost/final_{best_on_validation,best_fields_reference}.npz`, `trial_fields_allhist_recent_6_lr0.1_100it.json`, `audit_abl_*.json`. No new Colab output.

---

## Local notes from the Mac checkout (written Nov 30 to Dec 4, added Dec 5)

These entries were kept in an untracked local copy of this report while `main` was behind. Private connection values were removed. The local Dec 2 fraud-variable entry is omitted because the section above already covers it. Statements below such as "no commits on `main` yet" describe the time they were written.

## Mon Nov 30

### Planned experiment added to [EXPERIMENTS.md](../../EXPERIMENTS.md) (Orca item #27)
- Recorded in `EXPERIMENTS.md` under "Ideas pending (not tested)" (uncommitted working-tree edit on `main`):
  - **Idea:** end-to-end fine-tuning of the strongest Gemma-style transformer variant (`gemma_local` initially) in a new approach folder.
  - **Planned protocol:** matched recent protocol — 20k pre-training steps, 5% old rows, Colab L4; compare directly against the causal transformer baseline (**AP 0.948 ± 0.002** across 3 seeds on the 2.44M chronological test, without tuning on the test set); optional unseen-customer / grouped-by-user generalization evaluation.
  - **Status:** **planned / not tested yet** (no training runs, scripts, or scores recorded).

## Tue Dec 1

### HubIA DGX access investigation (Orca item #36)
- Investigated CentraleSupélec HubIA DGX cluster access for the SIA project account from official documentation (`https://hubia_dgx.pages.centralesupelec.fr`), tracked under worker `dispatch:ctx_70e1cbc8f31d` and worktree `dgx-setup` (branch `Farfire/dgx-setup` at `e01e2bb`, clean working tree).
- **Documented cluster details:** SSH-key-only login (`ssh hubia-dgx`); Slurm A100 partitions `interactive10`, `prod10`, `prod40`, `prod80` (24h max walltime).
- **Status:** **incomplete / blocked off-campus** — host is unreachable off-campus; requires CentraleSupélec Saclay eduroam or VPN connection and SSH key confirmation before live login and job-submission testing.

## Wed Dec 2

### HubIA DGX access decision (Orca item #36)
- Fabian chose **"Close it now"** for HubIA DGX access; the `dgx-setup` worktree (branch `Farfire/dgx-setup`) was removed and Orca item #36 was closed (`Done`).
- The documentation gathered on Dec 1 stands. Live SSH login and Slurm job-submission testing remain **untested**; testing later still requires CentraleSupélec Saclay eduroam or VPN and SSH key confirmation.

## Commits
- No commits on `main` yet in `2026-W49` (HEAD remains `e01e2bb`; `EXPERIMENTS.md` has the uncommitted Nov 30 edit above).

## Open items for meeting 4 (Thu Dec 3)
- Orca item #36 (HubIA DGX access) is closed (`Done`); live SSH login and Slurm job-submission testing remain untested and require Saclay eduroam or VPN plus SSH key confirmation if tested later.
- Ideas pending (not tested yet; see [EXPERIMENTS.md](../../EXPERIMENTS.md)): end-to-end fine-tuning of Gemma-style transformer (`gemma_local`, Orca item #27); 80k-step pretraining (transformer or GRU h256 L3); separate history and current-transaction embeddings fine-tuned end to end; per-field surprise features; autoencoder anomaly score; expanding-window walk-forward over 2004 / 2007 / 2010 / 2013 / 2016.
- Check how much of the 0.948 causal transformer AP comes from the merchant-state artefact (Italy rule alone: 0.764) and from fraud bursts.
- Still missing: the supervisor's CatBoost notebook; a real dataset with confirmed fraud labels; access for the third supervisor to the repo.

## 2026-12-03 18:12 CET · GitHub publication

- Prepared the SIA-facing publication on branch `Farfire/sia-publish-2026-12-03`: added the requested root-level `SIA_presentation.pdf`, the frozen-checkpoint fraud-variable audit (report, metrics and script), and updated the results and experiment indexes. The existing results-focused Dec 3 deck remains linked separately.

## 2026-12-03 18:15 CET · Pull request #5

- Opened [PR #5](https://github.com/Farfire/transaction-foundation-models/pull/5) from `Farfire/sia-publish-2026-12-03` to `main`; left open for review. It was later closed without merging; this turn integrates its commits as part of Fabian's request to merge every branch.

## 2026-12-03 19:02 CET · Reproduction package

- Added the [benchmark reproduction guide](../../reproduce/README.md) with the IBM dataset fingerprint, preprocessing and training code, and checkpoint evaluation. Verification matched token IDs on 128 input rows, both test-cohort digests, and sampled logits from all six final models against archived outputs. Full GPU runs were not repeated.

## 2026-12-04 09:55 CET · VPN and DGX access check (Orca item #58)

- Opened the FileSender transfer from the provided screenshot. It contains `Procedure VPN et connexion DGX _ Francais (2).pdf` and the VPN profile file; the transfer page requires a one-time email verification code before downloading. The tokenized link and VPN configuration were kept out of the repository and logs.
- Triggered FileSender's verification email. Connected Gmail searches for recent verification messages and Outlook search for a FileSender message returned no matching email; the connected Gmail mailbox is the personal mailbox, while the transfer is addressed to the student's account. No code was obtained, files were not downloaded, and VPN/SSH/GPU checks could not proceed. Awaiting a code from an accessible mailbox or other authorized delivery route.
- At 09:56 CET, Fabian supplied a Base64-encoded value. Its first component was tried as the verification code, but FileSender returned HTTP 400 `rest_bad_parameter`; the second component was not submitted. Asked Fabian which component is the code. Temporary transfer page and session files were removed after the failed check.

## 2026-12-04 10:54 CET · VPN DNS and DGX route diagnostics

- Read-only local checks while the VPN was connected: macOS selected the pushed DNS servers on `en0`, but `route -n get` sent both through the Wi-Fi gateway. Querying the pushed DNS server for the DGX A record timed out; the public resolver `1.1.1.1` returned an address.
- `route -n get` for the DGX address also selected `en0`, not the VPN interface. TCP checks to port 22 on the DGX hostname and on its address both timed out. No SSH authentication was reached and no configuration was changed.
- Conclusion: current DNS and DGX traffic are routed outside the VPN. The VPN session itself establishes successfully, but this profile/session does not route these destinations through the tunnel; VPN routing needs to be corrected by the school support team.

## 2026-12-03 18:15 CET · SIA publication PR

- Branch `Farfire/sia-publish-2026-12-03` records publication of root-level `SIA_presentation.pdf`, the fraud-variable audit, and updates to result/experiment indexes. PR [#5](https://github.com/Farfire/transaction-foundation-models/pull/5) was opened and left open for review (`cf93ab0`); no merge is recorded in the inspected refs.

## 2026-12-03 19:02 CET · Reproduction package

- Branch `Farfire/sia-reproducibility-2026-12-03` adds [`reproduce/README.md`](../../reproduce/README.md), a checksum-verified data/preprocessing/evaluation guide, run records, and checksums for two pretrained initializations and six fine-tuned checkpoints. Verification matched token IDs on 128 input rows, both test-cohort digests, and sampled logits from all six final models against archived outputs; full GPU runs were not repeated. Recorded by commit `9b95512`; this branch is present in the inspected refs, separate from local `main`.

## 2026-12-04 13:38 CET · Orca worktree audit

- GitHub main (`fe638cc`) already contains the commit checked out by both Orca worktrees (`e01e2bb`). Their local Git pointers reference the old repository path. Inspected both through the current Git metadata. The Glasscn checkout has an untracked `results/r3/dashboard/glass.html` prototype and browser artifacts. The project-status checkout in `mola` has only an ignored `.impeccable/hook.cache.json`.
- The clean temporary reproducibility checkout is pushed at `9b95512` and has three commits outside GitHub main. It has no pull request. The older publication PR #5 was closed without merging. No checkout or branch was removed or merged during this audit.

## 2026-12-04 21:05 CET · Evening review: Dec 2 presentation (missing from this local copy)

- Fabian ordered a presentation of the approaches for a school audience, then 15 follow-ups. The current French deck is `report_2026-12-03.tex` / `.pdf` (21 slides as of the fourteenth follow-up); no new experiment. Merged by PRs [#2](https://github.com/Farfire/transaction-foundation-models/pull/2), [#3](https://github.com/Farfire/transaction-foundation-models/pull/3) and [#4](https://github.com/Farfire/transaction-foundation-models/pull/4). Every order and change is in the [GitHub `main` version of this report](https://github.com/Farfire/transaction-foundation-models/blob/fe638cc/meetings/03_2026-11-19_to_2026-12-03/week_2026-W49_nov30-dec03.md); the [deck folder](https://github.com/Farfire/transaction-foundation-models/tree/fe638cc/meetings/03_2026-11-19_to_2026-12-03/reports/presentation_2026-12-03) is also there.

## 2026-12-04 21:05 CET · Evening review: SIA team repository publication (Dec 3)

- After an SIA request to push the slides, [PR #1 of the private repo `adrie1999/TFM_CS_2026`](https://github.com/adrie1999/TFM_CS_2026/pull/1) was merged on Dec 3 at 19:06 CET (`9718d5a`): French presentation, December 3 status, reproduction guide, run records and six fine-tuned checkpoints with two pretrained initializations. Commit `455655a` (19:22 CET) moved the December 3 files under `status_2026-12-03/`. Orca items #47 (fraud-variable audit) and #50 (publication) are Done.
- PR verification record: IBM archive checksum and both test-cohort digests matched; token IDs matched on 128 CSV rows; all eight checkpoints loaded strictly; largest absolute difference from the original CUDA logits 0.0047 on eight test histories per fine-tuned checkpoint. No full GPU run.
- Caveat stated in the [published status](https://github.com/Farfire/transaction-foundation-models/blob/9b95512/status_2026-12-03/README.md): the 5% old-row fraction was retained after looking at test results, so the headline scores are not an untouched estimate.

## 2026-12-04 21:05 CET · Evening review: correction to the Nov 25 CatBoost protocol

- The selected CatBoost (`recent`, 2.44M AP 0.860) did **not** use the 1M old training sample. [`scripts/r3_catboost.py`](../../scripts/r3_catboost.py) fits `recent` on `val_early` only (1,374,357 rows, 583 frauds) and refits on the whole validation period only (2,435,982 rows, 2,109 frauds); only `old_recent` adds the 1M sample. Scores are unchanged. The audit recorded this caveat in [RESULTS.md on GitHub `main`](https://github.com/Farfire/transaction-foundation-models/blob/fe638cc/RESULTS.md). The "1M sample + ..." wording in [week 2026-W48](week_2026-W48.md) and in the twelfth deck follow-up on GitHub `main` is wrong.

## 2026-12-04 21:05 CET · Evening review: Dec 4 DGX, backlog and branches

- Before the 10:54 diagnostics: Tunnelblick had one `AUTH_FAILED` attempt, then connected; "Route all IPv4 traffic through the VPN" was unchecked (split tunnel); `ssh -v` stalled at `Connecting to ... port 22`, before authentication. A French support email was drafted in the project chat; no record that it was sent. DGX SSH and GPU access remain untested.
- Orca items #58 (VPN / DGX access) and #27 (end-to-end Gemma-style transformer) were canceled with the reason "Removed from active task list at Fabian's request". The Gemma experiment was never run.
- Branch review (about 19:46 CET): nothing was deleted. `Farfire/sia-reproducibility-2026-12-03` keeps three commits outside GitHub `main`; `Farfire/glasscn-dashboard` holds an untracked prototype.
- Repository state at review time: local `main` is 27 commits behind `origin/main` (`fe638cc`), and this report is untracked locally while `origin/main` tracks a different version of the same file, so the two need a manual merge. GitHub reports `Farfire/transaction-foundation-models` as **public** (the Nov 28 order in week 2026-W48 said private). No record found here of whether meeting 4 took place; period 04 was not created.

## 2026-12-06 10:56 · Repository cleanup

- Local `main` was fast-forwarded to `origin/main` (`fe638cc`) and `Farfire/a100-rules` was merged (DGX A100 rule in `AGENTS.md`). The local W48/W49 reports and the Gemma-style idea row were kept and merged; private DGX values were removed from the local W49 notes. Worktrees `tfm-personal-repro`, `glasscn-dashboard` and `mola` were removed (the unfinished `glass.html` dashboard prototype was deleted at Fabian's request); branches `Farfire/sia-publish-2026-12-03` and `Farfire/sia-reproducibility-2026-12-03` were kept because they hold work outside `main`. No experiment was run.
