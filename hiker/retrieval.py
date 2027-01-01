"""Temporal descriptors, adapter subspaces, and sparse fusion weights."""
import torch


def segment_descriptor(tokens, segments):
    """R(Y): means of M contiguous segments, concatenated in temporal order. [B, L, d] -> [B, M * d]."""
    length, bounds = tokens.shape[1], range(segments + 1)
    cut = [m * length // segments for m in bounds]
    means = [tokens[:, a:b].mean(1) if b > a else tokens.mean(1) for a, b in zip(cut[:-1], cut[1:])]
    return torch.cat(means, 1)


class Subspace:
    """Adapter subspace with the normalized projection residual as its score (lower is better).

    centered: residual of z - mu relative to the leading principal directions.
    whitened: z is divided by the per-dimension standard deviation, and the basis spans the whitened mean and the
              leading principal directions of the whitened, centered descriptors. The query is not centered.
    """

    def __init__(self, mean, basis, scale=None, eps=1e-6):
        self.mean, self.basis, self.scale, self.eps = mean, basis, scale, eps

    @classmethod
    def fit(cls, batches, rank, kind="whitened", eps=1e-6):
        """batches: callable that returns an iterator of descriptors [B, D]. It is called twice, nothing is stored."""
        count, total, square = 0, 0.0, 0.0
        for z in batches():
            z = z.double()
            count, total, square = count + len(z), total + z.sum(0), square + (z * z).sum(0)
        if count < 2:
            raise ValueError("a subspace needs at least two reference descriptors")
        mean = total / count
        scale = None
        if kind == "whitened":
            scale = ((square / count - mean * mean).clamp(min=0) + eps).rsqrt()
        elif kind != "centered":
            raise ValueError(f"unknown score {kind!r}")
        scatter = torch.zeros(len(mean), len(mean), dtype=torch.float64, device=mean.device)
        for z in batches():
            z = z.double() - mean
            z = z if scale is None else z * scale
            scatter += z.T @ z
        values, vectors = torch.linalg.eigh(scatter / (count - 1))
        basis = vectors[:, values.argsort(descending=True)[:rank]]
        if scale is not None:
            direction = mean * scale
            basis = torch.cat([(direction / direction.norm().clamp(min=eps))[:, None], basis], 1)
        basis = torch.linalg.qr(basis)[0]
        return cls(mean.float(), basis.float(), None if scale is None else scale.float(), eps)

    def score(self, z):
        s = z - self.mean if self.scale is None else z * self.scale
        energy = s.square().sum(1)
        return (energy - (s @ self.basis).square().sum(1)) / (energy + self.eps) if self.scale is None \
            else 1 - (s @ self.basis).square().sum(1) / (energy + self.eps)

    def state_dict(self):
        return {"mean": self.mean, "basis": self.basis, "scale": self.scale, "eps": self.eps}


def fusion_weights(scores, top_k, inv_temp):
    """Softmax weights of the top-K adapters, zero for all others. scores [B, J], lower is better."""
    low, index = scores.topk(min(top_k, scores.shape[1]), dim=1, largest=False)
    return torch.zeros_like(scores).scatter_(1, index, torch.softmax(-inv_temp * low, 1))
