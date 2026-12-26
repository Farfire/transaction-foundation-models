# Rules for maintaining this repository

These rules apply to humans and AI assistants alike. `CLAUDE.md` points here.

## Startup reading, `HISTORY.md`, and `reports/`
- At the start of any task (small or big), read `AGENTS.md`, `PROJECT.md` (if present), and `HISTORY.md` / `RESULTS.md` first.
- Alongside the existing `RESULTS.md`, `HISTORY.md`, and weekly meeting reports (never delete or overwrite existing logs), publish a concise report in `reports/YYYY-MM-DD_<short-slug>.md` when appropriate (update the existing report on same-task follow-ups; create a new file for a different task), log it in `HISTORY.md` with the `history-md` skill (same task or follow-up: update its entry; new task: add a dated entry at the end). `RESULTS.md` is a table of exact scores, not a second log, and always commit and push to GitHub.

## Where things go
- **A new architecture or method is a new approach folder**: `approaches/NN_<short_name>/README.md`, numbered after the last one. Examples: GRU → transformer, a new pretraining objective, a new head type. Never edit an earlier approach's script to turn it into the new one.
- **Parameter changes go through command-line flags** (sizes, steps, learning rate, seeds, old-row fraction, split), in the existing script, so old runs stay reproducible.
- Code lives in `scripts/` (flat, shared imports). Shared helpers may be imported, but do not change their behaviour in a way that alters earlier results.
- Each approach README holds: what was tested, the architecture in plain words, data and protocol, the key score, the status (kept / dropped) and its scripts.

## Meetings, periods and weekly reports
- The project is organised by **supervisor meetings** in [`meetings/`](meetings/README.md). Folder `meetings/NN_<start>_to_<end>/` holds the work done **after** meeting NN and **before** meeting NN+1: its `README.md` (the meeting's orders and decisions, what was done, best results, links), one weekly report per week, and that period's documents.
- **The current period** is the highest-numbered folder (now `04_2026-12-03_to_next_meeting`: after meeting 4 on Thu 2026-12-03). All new work and reports go there.
- **Never start a new period yourself.** Create the next folder only when Fabian says the meeting took place. Then write the meeting's orders in the new README and set the end date of the previous folder.
- **One folder per interval between meetings**, with weekly report files inside it (never a separate folder per week). Each interval has a root `GOALS.md` with goals and deliverables for the next meeting, updated weekly with concise checkpoints as priorities progress.
- **One weekly report per calendar week** (Monday–Sunday): `week_<YYYY>-W<ww>.md` in the current period; when a meeting falls inside a week, split it in two files (`week_2026-W47_nov16-19.md` / `week_2026-W47_nov19-22.md`). Create the file at the start of the week and update it after every result.
- Weekly reports are **written for agents, not for Fabian**: complete and precise, facts only. Each one lists every order Fabian gave that week (close to his words), what was tested, the protocol, **exact scores** (for example "AP 0.948 ± 0.002 on the 2.44M test, 3 seeds"), and the exact path of every script, result file, Colab / Drive output (`My Drive/sia_colab/...`) and commit. Say plainly when a week had no recorded work.

## After every result
1. Update the approach's README and the current week's report.
2. Add a row to [RESULTS.md](RESULTS.md) (date, what was tested, data and protocol, score, script, result file). Never delete or rewrite old rows; if a result turns out wrong, add a caveat and a new row.
3. Update [HISTORY.md](HISTORY.md) (best score, status, ideas pending).
4. If it changes the best model or a headline baseline, update the results table in [README.md](README.md).

## Protocol
- **Choose models and hyperparameters on validation only.** The test sets are records: 100k (id digest `6f4c13c9765df4b3`) and 2.44M (`aaa9fb34a6a63301`). Never tune on them.
- Splits must respect time: training data comes before validation, validation before test. Random splits leak the future (see approach 10).
- **No training or dry runs on the Mac.** Train on the HubIA DGX A100 (skill `hubia-dgx`); the Mac only prepares data, collects results and writes docs.

## Compute
- Never run training (even tiny `--quick` dry runs) or heavy NumPy jobs on the full 24.4M events on the Mac (the M1 16 GB overheats). On the Mac, only read, edit and run short checks on small tensors. Smoke tests are the first minutes of the real A100 run.
- Colab (Pro), only as the approved fallback, follows the `google-colab` skill. The older runs were steered through Drive files (`sia_colab/run.sh` + `restart.flag` + `pre_restart.sh`); mounting Drive needs Fabian's click. Scripts find the synced Drive folder through `COLAB_DRIVE_DIR`.
- Measured speeds: Colab T4 vs M1 Pro MPS on the GRU: training 1.5× (batch 64) to 2.9× (batch 256) faster, inference 1.6×; an L4 is about 6×. XGBoost is 1.7× slower on a T4 GPU and 8× slower on Colab CPU (2 vCPU). A100 untested. Scoring flat decoders on the 2.44M test takes ~2.5 h per small model and ~7 h for NVIDIA's on the M1.

- **Always use the A100 for heavy work** that runs drastically faster there than on the M1 Pro: training transformers or GRUs, many epochs, pretraining, fine-tuning, full-test scoring, sweeps, multi-seed runs. Follow the `hubia-dgx` skill: it turns on the VPN by command (you always have access), runs Slurm jobs, backs results up, and alerts Fabian on his iPhone (`blocked-alert` skill) if access fails. Colab is only a fallback when Fabian approves it.
- DGX folders for this project: HOME `~/sia_fraud/`, SCRATCH `~/scratch/sia_fraud/`; never touch `~/anomalydino/`. The SIA legacy `~/venv` at the HOME root is not portable: create `~/sia_fraud/venv` instead. SCRATCH is wiped at 4 am for the whole account after 4 days without Slurm jobs, so never leave results only there. Private connection values stay out of this public repo (see the skill).

## Local data (never committed)
`data/` (raw IBM TabFormer CSV, embeddings, tokens, checkpoints), raw run outputs inside `results/` (`*.npz`, `*.npy`, `*.log`, `*.out`, checkpoints), `pragmatiq-benchmark/data/` and `vendor/` live only on Fabian's Mac. There is no backup of derived data (Fabian's decision): rebuild it with the commands in [README.md](README.md). `.venv` is rebuilt from `requirements.txt` (Python 3.12); the PRAGMATIQ scripts also need `vendor/pragmatiq` (see `pragmatiq-benchmark/README.md`).

## Never commit
Data (`data/`, csv / npz / parquet / zip), model weights (`*.pt`, `*.safetensors`, `adapter.*`), `vendor/`, `tmp/`, `output/`, credentials, or absolute personal paths. Use environment variables (for example `COLAB_DRIVE_DIR`) or flags instead. Keep files under 50 MB.

## Git
One feature branch per approach or piece of work, merged into `main` with a short English description.
At task completion, integrate all branches with unique commits into `main`, including older branches already present on the remote. Do not finish with a task branch's work left unmerged.
