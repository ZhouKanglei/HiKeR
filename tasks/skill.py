"""Cross-view referenced skill assessment on EgoExoLearn (rank-aware attention network on I3D features)."""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hiker.streams import blurry_stream, offline_stream, stage_order
from hiker.trainer import Task

GROUPS = {1: ("18",), 2: ("06",), 3: ("20",), 4: ("13", "14", "15")}  # activity group -> action ids
GROUP_OF = {a: g for g, actions in GROUPS.items() for a in actions}


class RankAwareAttention(nn.Module):
    """Scores a clip with several temporal attention filters."""

    def __init__(self, dim=1024, filters=3, hidden=256, attention=True):
        super().__init__()
        self.filters = filters
        self.attention = nn.ModuleList(nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Softmax(1))
                                       for _ in range(filters)) if attention else None
        self.score = nn.Sequential(nn.Linear(dim, 1), nn.Tanh())

    def forward(self, x):
        """[B, L, d] -> scores [B, filters], attention [B, L, filters], feature of the last filter [B, d]."""
        if self.attention is None:
            a = x.new_full((*x.shape[:2], self.filters), 1 / x.shape[1])
        else:
            a = torch.cat([f(x) for f in self.attention], 2)
        pooled = torch.einsum("bld,blf->bfd", x, a)
        return 2 * self.score(pooled).squeeze(2), a, pooled[:, -1]


def _margin(better, worse, reference, margin):
    """Attention scores have to separate the pair by more than uniform pooling does."""
    return F.relu(margin - (better - worse).min(1)[0] + reference).mean()


def _diversity(attention):
    eye = torch.eye(attention.shape[2], device=attention.device)
    return (attention.transpose(1, 2) @ attention - eye).flatten(1).norm(dim=1).mean()


class SkillTask(Task):
    """A batch is (better ego clip, worse ego clip, exo reference of the same action), each [B, L, d]."""

    def __init__(self, bank, root, annotations, cfg, seed, device="cuda"):
        self.bank, self.cfg, self.device = bank, cfg, device
        self.variant, self.rng = cfg["variant"], np.random.RandomState(seed)  # variant: rn or tl
        root, annotations = Path(root), Path(annotations)
        train, test = ([tuple(l.split()[:2]) for l in open(annotations / f"skill_{s}.txt") if l.strip()] for s in ("train", "val"))
        names = sorted({n for pair in train + test for n in pair})
        self.row = {n: i for i, n in enumerate(names)}
        load = lambda p: torch.from_numpy(np.load(p)["arr_0"][0].astype(np.float32))
        self.clips = torch.stack([load(root / "release_feature_ego_i3d" / f"{n}.npz") for n in names]).to(device)
        self.exo = {}
        for folder in ("06", "18", "20", "131415"):
            files = sorted((root / "release_feature_exo_i3d" / folder).glob("*.npz"))
            self.exo[folder] = torch.stack([load(f) for f in files]).to(device)
        group = lambda pair: GROUP_OF.get(pair[0].split("_")[0])
        order = stage_order(GROUPS, seed)
        if cfg["protocol"] == "general":
            self.train = blurry_stream(train, group, order, seed, key_of=" ".join)
        else:
            self.train = offline_stream(train, group, order)
        self.test = offline_stream(test, group, order)
        self.scorers = nn.ModuleDict({"pos": RankAwareAttention(), "neg": RankAwareAttention()}).to(device)
        self.uniform = RankAwareAttention(filters=1, attention=False).to(device)
        attention = [p for n, p in self.scorers.named_parameters() if "attention" in n]
        scoring = [p for n, p in self.scorers.named_parameters() if "attention" not in n]
        self.opt_score = torch.optim.Adam([*self.uniform.parameters(), *scoring], cfg["lr"])
        self.opt_attention = torch.optim.Adam(attention, 0.1 * cfg["lr"])
        self.phase, self.heads = 0, []

    def stages(self):
        return len(self.test)

    def test_sizes(self):
        return [len(s) for s in self.test]

    # ---------------------------------------------------------------- data
    def _batches(self, pairs, shuffle=False, drop_last=False):
        index = torch.tensor([[self.row[a], self.row[b]] for a, b in pairs], device=self.device)
        folders = [f if (f := a.split("_")[0]) in self.exo else "131415" for a, _ in pairs]
        order, size = torch.randperm(len(pairs)) if shuffle else torch.arange(len(pairs)), self.cfg["batch_size"]
        for rows in order.split(size):
            if drop_last and len(rows) < size:
                return
            exo = torch.stack([self.exo[folders[i]][self.rng.randint(len(self.exo[folders[i]]))] for i in rows.tolist()])
            rows = rows.to(self.device)
            yield self.clips[index[rows, 0]], self.clips[index[rows, 1]], exo

    def train_batches(self, t):
        return self._batches(self.train[t], shuffle=True, drop_last=self.cfg["protocol"] == "general")

    def references(self, t):
        return lambda: (torch.cat(batch[:2]) for batch in self._batches(self.train[t]))  # both ego clips

    def selector_references(self, t):
        return lambda: (torch.cat(batch) for batch in self._batches(self.train[t]))  # ego clips and exo references

    # ---------------------------------------------------------------- training
    def begin_stage(self, t, groups):
        cfg = self.cfg
        self.opt_bank = torch.optim.Adam([{"params": groups["adapter"], "lr": cfg["lr"] * cfg["adapter_lr_mult"]},
                                          {"params": groups["prompt"], "lr": cfg["lr"] * cfg["prompt_lr_mult"]}])
        if t and not cfg["train_head_after_stage1"]:
            self.scorers.requires_grad_(False)
            self.uniform.requires_grad_(False)

    def train_step(self, batch):
        """Scoring layers and attention layers are updated in alternating steps, the prompt-adapter pair in each step."""
        better, worse, exo = batch
        noise = 0.01 * torch.randn(better.shape[1:], device=self.device)
        better, worse, exo = self.bank(better + noise), self.bank(worse + noise), self.bank(exo)
        if self.variant == "rn":  # relation network: the exo reference is joined along time
            better, worse = torch.cat([better, exo], 1), torch.cat([worse, exo], 1)
        out_b = {k: m(better) for k, m in self.scorers.items()}
        out_w = {k: m(worse) for k, m in self.scorers.items()}
        reference = (self.uniform(better)[0] - self.uniform(worse)[0]).mean(1)
        cfg = self.cfg
        if self.phase == 0:
            loss = F.relu(cfg["margin"] - reference).mean()
            loss = loss + sum(F.relu(cfg["margin"] - (out_b[k][0] - out_w[k][0]).mean(1)).mean() for k in out_b)
        else:
            loss = sum(_margin(out_b[k][0], out_w[k][0], reference, 0.05) for k in out_b)
            loss = loss + _margin(out_b["pos"][0], out_w["neg"][0], reference, 0.15)
            loss = loss + 0.1 * sum(_diversity(o[k][1]) for o in (out_b, out_w) for k in out_b)
            if self.variant == "tl":  # triplet loss with the exo reference as anchor
                for k, m in self.scorers.items():
                    anchor = m(exo)[2]
                    gap = (anchor - out_w[k][2]).norm(dim=1) - (anchor - out_b[k][2]).norm(dim=1)
                    loss = loss + 0.1 * F.softplus(-gap).mean()
        if not torch.isfinite(loss):
            for o in (self.opt_score, self.opt_attention, self.opt_bank):
                o.zero_grad()
            return
        loss.backward()
        self.opt_bank.step()
        self.opt_bank.zero_grad()
        active = self.opt_score if self.phase == 0 else self.opt_attention
        active.step()
        active.zero_grad()
        self.phase = 1 - self.phase

    def end_stage(self, t):
        if self.cfg["stage_heads"]:
            self.heads.append(copy.deepcopy(self.scorers).eval().requires_grad_(False))

    # ---------------------------------------------------------------- evaluation
    def _score(self, scorers, x):
        return sum(m(x)[0].mean(1) for m in scorers.values())

    def pair_margins(self, batch):
        """score(better) - score(worse) for one batch."""
        better, worse, exo = batch
        if self.cfg["pair_shared"]:  # both clips use one prompt and one set of adapter weights
            routes = [self.bank.retrieve(better, worse)] * 2
        else:
            routes = [self.bank.retrieve(x) for x in (better, worse)]
        # The exo reference takes its prompt from the clip it is compared with, or selects its own one.
        own = None if self.cfg["pair_shared"] else self.bank.select_prompt(exo)
        scores = []
        for clip, (prompt, weights) in zip((better, worse), routes):
            views = [(clip, prompt)] + ([(exo, prompt if own is None else own)] if self.variant == "rn" else [])
            if self.heads:  # one frozen scorer per stage, fused on the level of predictions
                total = 0
                for j, head in enumerate(self.heads):
                    h = torch.cat([self.bank.apply_pair(x, c, j) for x, c in views], 1)
                    total = total + weights[:, j] * self._score(head, h)
                scores.append(total)
            else:
                h = torch.cat([self.bank.fuse_features(x, c, weights) for x, c in views], 1)
                scores.append(self._score(self.scorers, h))
        return scores[0] - scores[1]

    def evaluate(self, t, j):
        correct = sum(int((self.pair_margins(b) > 0).sum()) for b in self._batches(self.test[j]))
        return correct / len(self.test[j])
