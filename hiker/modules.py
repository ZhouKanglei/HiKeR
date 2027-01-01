"""Prompts, residual adapters, and the closed-form prompt selector."""
import torch
import torch.nn.functional as F
from torch import nn


class PromptBank(nn.Module):
    """One additive prompt per stage. A prompt holds `segments` vectors that are repeated over contiguous token
    segments, and a learned scalar gate scales it. The effective prompt p_c of the paper is gate * expanded vectors."""

    def __init__(self, dim, segments=1, init_std=0.02):
        super().__init__()
        self.dim, self.segments, self.init_std = dim, segments, init_std
        self.vectors, self.gates = nn.ParameterList(), nn.ParameterList()

    def __len__(self):
        return len(self.vectors)

    def add(self):
        """New prompts start at the mean of the preceding ones."""
        device = self.vectors[0].device if len(self) else None
        if len(self):
            vector = torch.stack([v.detach() for v in self.vectors]).mean(0)
            gate = torch.stack([g.detach() for g in self.gates]).mean(0)
        else:
            vector = nn.init.trunc_normal_(torch.empty(self.segments, self.dim), std=self.init_std)
            gate = torch.ones(())
        self.vectors.append(nn.Parameter(vector.to(device)))
        self.gates.append(nn.Parameter(gate.to(device)))

    def effective(self, length):
        """All prompts as [stages, length, dim]."""
        index = torch.arange(length, device=self.vectors[0].device) * self.segments // length
        return torch.stack([g * v[index] for g, v in zip(self.gates, self.vectors)])

    def forward(self, tokens, index):
        """tokens [B, L, d], index: stage of the prompt, an int or [B]."""
        if isinstance(index, int):
            position = torch.arange(tokens.shape[1], device=tokens.device) * self.segments // tokens.shape[1]
            return tokens + self.gates[index] * self.vectors[index][position]
        return tokens + self.effective(tokens.shape[1])[index]


class Adapter(nn.Module):
    """A_j(y) = y + alpha_j * W_up GELU(W_down LN(y))."""

    def __init__(self, dim, bottleneck=64, scale_init=0.0):
        super().__init__()
        self.norm, self.down, self.up = nn.LayerNorm(dim), nn.Linear(dim, bottleneck), nn.Linear(bottleneck, dim)
        for layer in (self.down, self.up):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, y):
        return y + self.scale * self.up(F.gelu(self.down(self.norm(y))))


class PromptSelector(nn.Module):
    """Ridge classifier of the stage on u = ReLU(Omega * mean token). Only sums are kept, no examples."""

    def __init__(self, dim, features=2048, ridge=1e4, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.ridge = ridge
        self.register_buffer("omega", torch.randn(dim, features, generator=generator, dtype=torch.float64))
        self.register_buffer("gram", torch.zeros(features, features, dtype=torch.float64))
        self.register_buffer("sums", torch.zeros(features, 0, dtype=torch.float64))
        self.register_buffer("weight", torch.zeros(features, 0, dtype=torch.float64))

    def feature(self, mean_token):
        return F.relu(mean_token.detach().double() @ self.omega)

    @torch.no_grad()
    def begin_stage(self):
        self.sums = torch.cat([self.sums, self.sums.new_zeros(len(self.sums), 1)], 1)

    @torch.no_grad()
    def observe(self, mean_token):
        u = self.feature(mean_token)
        self.gram += u.T @ u
        self.sums[:, -1] += u.sum(0)

    @torch.no_grad()
    def solve(self):
        eye = torch.eye(len(self.gram), dtype=self.gram.dtype, device=self.gram.device)
        self.weight = torch.linalg.solve(self.gram + self.ridge * eye, self.sums)

    def logits(self, mean_token):
        """Stage scores. softmax(logits) is p_sem(c | x)."""
        return self.feature(mean_token) @ self.weight
