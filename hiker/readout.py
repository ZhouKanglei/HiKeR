"""Closed-form ridge readout on frozen features. Optional.

Only additive sums are kept, so updating it stage by stage gives the same solution as fitting it once on all data.
"""
import torch
import torch.nn.functional as F


def random_relu_features(frames, size=4096, seed=0):
    """Mean and standard deviation of unit-norm frame features, each mapped to `size` random ReLU features."""
    x = F.normalize(frames.float(), dim=-1).double()
    omega = torch.randn(x.shape[-1], size, generator=torch.Generator().manual_seed(seed)).double() / x.shape[-1] ** 0.5
    omega = omega.to(x.device)
    return torch.cat([F.relu(x.mean(1) @ omega), F.relu(x.std(1) @ omega)], 1)


class ClosedFormReadout:
    def __init__(self, ridge=1.0):
        self.ridge, self.count, self.x, self.y, self.xx, self.xy = ridge, 0, 0, 0, 0, 0

    @torch.no_grad()
    def observe(self, features, targets):
        """features [B, D], targets [B, C] (one-hot classes or binary criteria)."""
        x, y = features.double(), targets.double()
        self.count, self.x, self.y = self.count + len(x), self.x + x.sum(0), self.y + y.sum(0)
        self.xx, self.xy = self.xx + x.T @ x, self.xy + x.T @ y

    @torch.no_grad()
    def solve(self):
        """The ridge is relative to the mean diagonal of the centered Gram matrix."""
        gram = self.xx - torch.outer(self.x, self.x) / self.count
        cross = self.xy - torch.outer(self.x, self.y) / self.count
        eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
        self.weight = torch.linalg.solve(gram + self.ridge * gram.diagonal().mean() * eye, cross)

    def __call__(self, features):
        return (features.double() - self.x / self.count) @ self.weight + self.y / self.count
