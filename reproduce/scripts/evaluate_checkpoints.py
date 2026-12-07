"""Score the published weights on the original chronological cohorts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import r3_colab_train as train
from r3_common import digest
from r3_probe import scored

SPECS = {
    "gru": {"arch": "gru", "hid": 512, "layers": 2, "d": 256},
    "causal_transformer": {"arch": "causal", "hid": 0, "layers": 4, "d": 256},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/colab/ibm_events.npz"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="new directory for evaluation outputs")
    parser.add_argument("--model", choices=SPECS, action="append", help="default: both models")
    parser.add_argument("--seed", type=int, choices=(1, 2, 42), action="append", help="default: all three seeds")
    parser.add_argument("--batch", type=int, default=4096, help="decrease on GPUs with less memory")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    args.work.mkdir(parents=True)
    train.A = SimpleNamespace(quick=False, split="recent", old_frac=0.05, work=args.work)
    data = train.Data(args.data)
    ids = data.ids["test"]
    if (len(ids), int(data.y["test"].sum()), digest(ids[:100_000]), digest(ids)) != (
        2_442_795, 2_724, "6f4c13c9765df4b3", "aaa9fb34a6a63301"
    ):
        raise SystemExit("The data does not reproduce the original test cohorts.")

    for family in args.model or SPECS:
        for seed in args.seed or (42, 1, 2):
            name = f"{family}_seed_{seed}"
            net = train.FraudNet(train.build(SPECS[family])).to(train.DEV)
            checkpoint = args.checkpoints / family / f"seed_{seed}.pt"
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
            val = train.scores(data, net, "val", bs=args.batch)
            test = train.scores(data, net, "test", bs=args.batch)
            report = scored(data.y, val, test)
            (args.work / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
            np.save(args.work / f"{name}_test_logits.npy", test)
            print(name, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
