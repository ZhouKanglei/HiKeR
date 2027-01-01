"""HiKeR on your own pre-extracted features. Example:
python train_features.py --train train.npz --test test.npz --kind clip --setting ac --protocol general"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from hiker import HiKeR
from hiker.trainer import run, seed_everything, summary
from tasks.generic import FeatureTask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--kind", choices=("clip", "frame", "retrieval", "criteria"), required=True)
    p.add_argument("--setting", default="ac", help="entry of configs/bank.yaml with the bank settings")
    p.add_argument("--protocol", choices=("general", "offline"), default="general")
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cfg = yaml.safe_load(open(Path(__file__).parent / "configs/bank.yaml"))[args.protocol][args.setting]
    train, test = np.load(args.train), np.load(args.test)
    seed_everything(args.seed)
    keys = ("top_k", "bottleneck", "rank", "inv_temp", "score")
    bank = HiKeR(train["tokens"].shape[-1], **{k: cfg[k] for k in keys}, seed=args.seed).to(args.device)
    outputs = train["target"].shape[1] if args.kind == "criteria" else int(max(train["target"].max(), test["target"].max())) + 1
    task = FeatureTask(bank, train, test, args.kind, outputs, cfg["lr"], cfg["batch_size"], args.protocol, args.seed,
                       cfg.get("fusion", "features"), args.device)
    print(json.dumps(summary(run(task, bank, args.epochs or cfg["epochs"])), indent=1))


if __name__ == "__main__":
    main()
