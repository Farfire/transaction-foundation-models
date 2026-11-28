# Rules for maintaining this repository

These rules apply to humans and AI assistants alike. `CLAUDE.md` points here.

## Where things go
- **A new architecture or method is a new approach folder**: `approaches/NN_<short_name>/README.md`, numbered after the last one. Examples: GRU → transformer, a new pretraining objective, a new head type. Never edit an earlier approach's script to turn it into the new one.
- **Parameter changes go through command-line flags** (sizes, steps, learning rate, seeds, old-row fraction, split), in the existing script, so old runs stay reproducible.
- Code lives in `scripts/` (flat, shared imports). Shared helpers may be imported, but do not change their behaviour in a way that alters earlier results.
- Each approach README holds: what was tested, the architecture in plain words, data and protocol, the key score, the status (kept / dropped) and its scripts.

## After every result
1. Update the approach's README.
2. Add a row to [RESULTS.md](RESULTS.md) (date, what was tested, data and protocol, score, script, result file). Never delete or rewrite old rows; if a result turns out wrong, add a caveat and a new row.
3. Update [EXPERIMENTS.md](EXPERIMENTS.md) (best score, status, ideas pending).
4. If it changes the best model or a headline baseline, update the results table in [README.md](README.md).

## Protocol
- **Choose models and hyperparameters on validation only.** The test sets are records: 100k (id digest `6f4c13c9765df4b3`) and 2.44M (`aaa9fb34a6a63301`). Never tune on them.
- Splits must respect time: training data comes before validation, validation before test. Random splits leak the future (see approach 10).
- **No training or dry runs on the Mac.** Train on a GPU (Google Colab); the Mac only prepares data, collects results and writes docs.

## Never commit
Data (`data/`, csv / npz / parquet / zip), model weights (`*.pt`, `*.safetensors`, `adapter.*`), `vendor/`, `tmp/`, `output/`, PDFs, credentials, or absolute personal paths. Use environment variables (for example `COLAB_DRIVE_DIR`) or flags instead. Keep files under 50 MB.

## Git
One feature branch per approach or piece of work, merged into `main` with a short English description.
