"""Template tasks on pre-extracted token features, one per output type. Starting points for new data, not the task
pipelines behind the results of the paper.

Data: one .npz per split with
    tokens  float [N, L, d]
    target  clip: int [N] | frame: int [N, L] | retrieval: int [N] | criteria: float [N, C], 1 = compliant
    group   int [N]    activity group, used for the stages
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hiker.metrics import accuracy, retrieval_map, violation_f1
from hiker.streams import blurry_stream, offline_stream, stage_order
from hiker.trainer import Task


class FeatureTask(Task):
    """kind: clip (classification), frame (segmentation), retrieval (sequence verification), criteria (verification)."""

    def __init__(self, bank, train, test, kind, outputs, lr=5e-5, batch_size=32, protocol="general", seed=42,
                 fusion="features", device="cuda"):
        self.bank, self.kind, self.lr, self.batch_size, self.fusion, self.device = bank, kind, lr, batch_size, fusion, device
        as_tensor = lambda data: {k: torch.as_tensor(np.asarray(data[k])).to(device) for k in ("tokens", "target", "group")}
        self.train_data, self.test_data = as_tensor(train), as_tensor(test)
        order = stage_order(set(self.train_data["group"].tolist()), seed)
        index = lambda data: list(range(len(data["tokens"])))
        train_group, test_group = self.train_data["group"].tolist(), self.test_data["group"].tolist()
        if protocol == "general":
            self.train = blurry_stream(index(self.train_data), train_group.__getitem__, order, seed)
        else:
            self.train = offline_stream(index(self.train_data), train_group.__getitem__, order)
        self.test = offline_stream(index(self.test_data), test_group.__getitem__, order)
        self.head = nn.Linear(bank.dim, outputs).to(device)
        self.opt_head = torch.optim.AdamW(self.head.parameters(), lr)

    def stages(self):
        return len(self.test)

    def _batches(self, data, index, shuffle=False):
        index = torch.tensor(index, device=self.device)
        index = index[torch.randperm(len(index), device=self.device)] if shuffle else index
        for rows in index.split(self.batch_size):
            yield data["tokens"][rows].float(), data["target"][rows]

    def train_batches(self, t):
        return self._batches(self.train_data, self.train[t], shuffle=True)

    def references(self, t):
        return lambda: (x for x, _ in self._batches(self.train_data, self.train[t]))

    def begin_stage(self, t, groups):
        self.opt_bank = torch.optim.AdamW(groups["adapter"] + groups["prompt"], self.lr)

    def predict(self, h):
        """Adapted tokens -> prediction."""
        return self.head(h) if self.kind == "frame" else self.head(h.mean(1))

    def train_step(self, batch):
        tokens, target = batch
        out = self.predict(self.bank(tokens))
        if self.kind == "criteria":
            loss = F.binary_cross_entropy_with_logits(out, target.float())
        else:  # retrieval is trained as classification of the sequence label, the output is the embedding
            loss = F.cross_entropy(out.flatten(0, -2), target.flatten())
        for o in (self.opt_head, self.opt_bank):
            o.zero_grad()
        loss.backward()
        for o in (self.opt_head, self.opt_bank):
            o.step()

    def infer(self, tokens):
        prompt, weights = self.bank.retrieve(tokens)
        if self.fusion == "predictions":
            return self.bank.fuse_predictions(tokens, self.predict, prompt, weights)
        return self.predict(self.bank.fuse_features(tokens, prompt, weights))

    def evaluate(self, t, j):
        pairs = [(self.infer(x), y) for x, y in self._batches(self.test_data, self.test[j])]
        out, target = torch.cat([p for p, _ in pairs]), torch.cat([y for _, y in pairs]).cpu().numpy()
        if self.kind == "criteria":
            return violation_f1(out.sigmoid().cpu().numpy(), target)
        if self.kind == "retrieval":
            z = F.normalize(out, dim=1)
            return retrieval_map((1 - z @ z.T).cpu().numpy(), target, target, exclude=np.eye(len(z), dtype=bool))
        return accuracy(out.argmax(-1).cpu().numpy(), target)
