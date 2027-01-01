"""The HiKeR bank: paired prompts and adapters, prompt selection, context-conditioned adapter retrieval, fusion."""
import torch
from torch import nn

from .modules import Adapter, PromptBank, PromptSelector
from .retrieval import Subspace, fusion_weights, segment_descriptor


class HiKeR(nn.Module):
    """Sits between an encoder that outputs tokens [B, L, d] and a prediction head.

    Training of stage t:
        params = bank.begin_stage()          # {"prompt": [...], "adapter": [...]}, the only trainable bank parameters
        h = bank(tokens)                     # bank.training is True: A_t(H + p_t)
        bank.end_stage(batches)              # batches() yields reference tokens [B, L, d]
    Inference, no stage label:
        h = bank.eval()(tokens)              # feature fusion
        y = bank.fuse_predictions(tokens, f) # prediction fusion, f maps adapted tokens to predictions
    """

    def __init__(self, dim, top_k=2, bottleneck=64, rank=32, inv_temp=10.0, segments=4, score="whitened",
                 prompt_segments=1, adapter_scale_init=0.0, selector_features=2048, selector_ridge=1e4, eps=1e-6,
                 seed=0):
        super().__init__()
        self.dim, self.top_k, self.bottleneck, self.rank = dim, top_k, bottleneck, rank
        self.inv_temp, self.segments, self.score, self.eps = inv_temp, segments, score, eps
        self.adapter_scale_init = adapter_scale_init
        self.prompts, self.adapters = PromptBank(dim, prompt_segments), nn.ModuleList()
        self.selector = PromptSelector(dim, selector_features, selector_ridge, seed)
        self.subspaces = []

    @property
    def stages(self):
        return len(self.adapters)

    # ---------------------------------------------------------------- training
    def begin_stage(self):
        for p in self.parameters():
            p.requires_grad_(False)
        adapter = Adapter(self.dim, self.bottleneck, self.adapter_scale_init)
        if self.stages:
            adapter.load_state_dict(self.adapters[-1].state_dict())
        self.adapters.append(adapter.to(self.selector.omega.device))
        self.prompts.add()
        self.prompts.to(self.selector.omega.device)
        groups = {"prompt": [self.prompts.vectors[-1], self.prompts.gates[-1]], "adapter": list(adapter.parameters())}
        for p in groups["prompt"] + groups["adapter"]:
            p.requires_grad_(True)
        return groups

    @torch.no_grad()
    def end_stage(self, batches, selector_batches=None):
        """Freeze the pair, update the selector, and fit the subspace of the new adapter on prompted descriptors.
        `selector_batches` is only needed if the selector uses other reference clips than the subspace."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.selector.begin_stage()
        for tokens in (selector_batches or batches)():
            self.selector.observe(tokens.mean(1))
        self.selector.solve()
        t = self.stages - 1

        def descriptors():
            return (segment_descriptor(self.prompts(x, t), self.segments) for x in batches())
        self.subspaces.append(Subspace.fit(descriptors, self.rank, self.score, self.eps))

    # ---------------------------------------------------------------- retrieval
    def select_prompt(self, *views):
        """Most probable stage of each clip. Several views share one prompt: their selector scores are summed."""
        return sum(self.selector.logits(x.mean(1)) for x in views).argmax(1)

    @torch.no_grad()
    def retrieve(self, *views, prompt=None):
        """Return (prompt [B], weights [B, t]). The clip with its prompt is one common query for all adapters.
        Several views share the prompt and the mean adapter score."""
        prompt = self.select_prompt(*views) if prompt is None else prompt
        scores = 0
        for tokens in views:
            z = segment_descriptor(self.prompts(tokens, prompt), self.segments)
            scores = scores + torch.stack([s.score(z) for s in self.subspaces], 1)
        return prompt, fusion_weights(scores / len(views), self.top_k, self.inv_temp)

    # ---------------------------------------------------------------- fusion
    def apply_pair(self, tokens, prompt, j):
        """A_j(H + p_prompt) for every clip of the batch."""
        return self.adapters[j](self.prompts(tokens, prompt))

    def fuse_predictions(self, tokens, heads, prompt=None, weights=None):
        """sum_j w_j f(A_j(H_c)). `heads` is one callable or a list with one callable per stage.
        Only the selected adapters are run."""
        if weights is None:
            prompt, weights = self.retrieve(tokens, prompt=prompt)
        prompted, output = self.prompts(tokens, prompt), None
        for j in range(self.stages):
            rows = weights[:, j].nonzero().squeeze(1)
            if not len(rows):
                continue
            head = heads[j] if isinstance(heads, (list, tuple)) else heads
            y = head(self.adapters[j](prompted[rows]))
            output = y.new_zeros(len(tokens), *y.shape[1:]) if output is None else output
            output[rows] += weights[rows, j].view(-1, *[1] * (y.dim() - 1)).to(y.dtype) * y
        return output

    def fuse_features(self, tokens, prompt=None, weights=None):
        return self.fuse_predictions(tokens, lambda h: h, prompt, weights)

    def forward(self, tokens):
        if self.training:
            return self.adapters[-1](self.prompts(tokens, self.stages - 1))
        return self.fuse_features(tokens)
