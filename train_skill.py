"""Continual skill assessment with HiKeR. Example: python train_skill.py --protocol general --variant rn --seed 42"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from hiker import HiKeR
from hiker.trainer import run, seed_everything, summary
from tasks.skill import SkillTask

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=("general", "offline"), default="general")
    p.add_argument("--variant", choices=("rn", "tl"), default="rn", help="relation network or triplet loss")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", default=ROOT / "data/skill_benchmark_i3d", help="folder with the two I3D feature folders")
    p.add_argument("--annotations", default=ROOT / "data/skill_annotations", help="folder with skill_train.txt and skill_val.txt")
    p.add_argument("--config", default=ROOT / "configs/skill.yaml")
    p.add_argument("--epochs", type=int, help="override the epochs per stage")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, help="folder for results.json and the weights")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))[args.protocol]
    seed_everything(args.seed)
    bank = HiKeR(1024, **cfg["bank"], seed=args.seed).to(args.device)
    task = SkillTask(bank, args.data, args.annotations, {**cfg["task"], "protocol": args.protocol, "variant": args.variant},
                     args.seed, args.device)
    matrix = run(task, bank, args.epochs or cfg["epochs"])
    report = {"args": {k: str(v) for k, v in vars(args).items() if k not in ("data", "annotations", "output")},
              "summary": summary(matrix), "matrix": matrix.values.tolist()}
    print(json.dumps(report["summary"], indent=1))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=1))
        torch.save({"bank": bank.state_dict(), "subspaces": [s.state_dict() for s in bank.subspaces],
                    "scorers": task.scorers.state_dict()}, args.output / "model.pt")


if __name__ == "__main__":
    main()
