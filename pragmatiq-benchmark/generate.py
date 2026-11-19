"""Generate three independent Pragmatiq worlds, one per benchmark split."""
import argparse
from pathlib import Path

from pragmatiq import api

ROOT = Path(__file__).resolve().parent
WORLDS = {"train": (6000, 87201), "validation": (1600, 87202), "test": (5200, 87203), "test_2m": (9000, 87204)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=WORLDS)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    users, seed = WORLDS[args.split]
    out = ROOT / "data" / args.split
    if (out / "manifest.json").is_file():
        raise SystemExit(f"Already generated: {out}")
    config = dict(n_users=users, seed=seed, months=18, eval_month_credit=6,
                  eval_month_short=12, fraud_rate=.04, missing_field_rate=.02)
    api.synthesize(config, out=out, write_report=False, n_workers=args.workers)
