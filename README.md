# HiKeR

Code for the paper *Continual Egocentric and Exocentric Learning via Hierarchical Knowledge Retrieval*.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of HiKeR: training and inference">
</p>

HiKeR adds one prompt and one residual adapter per learning stage on top of a video encoder or pre-extracted features. At
inference it picks a prompt from the clip, uses the prompted clip as one query to score all adapters, and fuses the best
ones. It needs no stage label and stores no training examples.

The code is general. We use skill assessment on EgoExoLearn as the example below.

## Installation

```bash
pip install -r requirements.txt
python -m pytest tests -q        # CPU, a few seconds
```

## Quick start

`HiKeR` sits between an encoder that outputs tokens `[B, L, d]` and any prediction head.

```python
from hiker import HiKeR

bank = HiKeR(dim=512, top_k=2, bottleneck=64, rank=16, inv_temp=15, score="centered").cuda()
for stage in stages:
    groups = bank.begin_stage()                       # new trainable {"prompt": [...], "adapter": [...]}
    bank.train()
    ...                                               # loss(head(bank(tokens)), target), step on groups and head
    bank.end_stage(lambda: (tokens for tokens in reference_loader))
bank.eval()
h = bank(tokens)                                      # fused features
y = bank.fuse_predictions(tokens, head)               # or fused predictions
```

## Train on your own features

```bash
python train_features.py --train train.npz --test test.npz --kind clip --setting ac --protocol general
```

`--kind` is `clip` (classification), `frame` (segmentation), `retrieval` (sequence verification), or `criteria`
(multi-label verification). The data format is described in `tasks/generic.py`. `--protocol` is `general` (one pass,
blurry stage boundaries) or `offline` (several epochs, disjoint stages). To add a task, subclass `Task` in
`hiker/trainer.py`.

## Example: skill assessment on EgoExoLearn

This repository uses the skill assessment task of [EgoExoLearn](https://github.com/OpenGVLab/EgoExoLearn) as its worked
example. Given two egocentric clips of the same action and an exocentric reference, the model predicts which clip shows
the better execution. The four activity groups are learned one after another.

This release covers skill assessment on EgoExoLearn. Code for the other tasks will be added.

1. Download the I3D features and the annotations, and arrange them as described in [data/README.md](data/README.md).
2. Train and evaluate. `--variant` is `rn` (relation network) or `tl` (triplet loss).

   ```bash
   python train_skill.py --protocol general --variant rn --seed 42 --output outputs/general_rn_42
   python train_skill.py --protocol offline --variant rn --seed 0 --output outputs/offline_rn_0
   ```

3. The script prints the accuracy after every stage and writes the final, anytime, and forgetting scores to
   `results.json` and the weights to `model.pt` in the output folder.

The settings are in `configs/skill.yaml`, and the task code is in `tasks/skill.py`.

## Repository layout

| Path | Content |
|---|---|
| `hiker/model.py` | HiKeR bank: training stages, retrieval, fusion |
| `hiker/modules.py` | Prompts, residual adapters, prompt selector |
| `hiker/retrieval.py` | Segment descriptor, adapter subspaces, fusion weights |
| `hiker/readout.py` | Closed-form ridge readout |
| `hiker/streams.py`, `hiker/metrics.py`, `hiker/trainer.py` | Learning protocols, metrics, training loop |
| `tasks/`, `train_*.py` | EgoExoLearn skill assessment as the example, templates for other tasks |
| `configs/` | Settings of all ten tasks under both protocols |

## Acknowledgments

The skill scorer and its losses follow [EgoExoLearn](https://github.com/OpenGVLab/EgoExoLearn). The blurry class stream
follows Si-Blurry, and the prompt selector follows RanPAC and FlyPrompt.

## License

[MIT](LICENSE). The EgoExoLearn and EgoExo-Fitness data are not included and keep their own terms.
