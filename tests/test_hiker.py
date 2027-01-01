"""Checks of the library against the equations of the paper. Run: python -m pytest tests -q (CPU, a few seconds)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from hiker import HiKeR, Subspace, fusion_weights, segment_descriptor
from hiker.metrics import PerformanceMatrix, edit_distance_at, retrieval_map, topk_recall, violation_f1
from hiker.readout import ClosedFormReadout, random_relu_features
from hiker.streams import blurry_class_stream, blurry_stream, offline_stream
from hiker.trainer import run
from tasks.generic import FeatureTask


def make_bank(score="centered", stages=4, **kwargs):
    torch.manual_seed(0)
    bank = HiKeR(16, rank=3, bottleneck=8, score=score, selector_features=64, selector_ridge=1.0, adapter_scale_init=0.5, **kwargs)
    data = [torch.randn(40, 8, 16) + 2 * torch.randn(16) for _ in range(stages)]
    for x in data:
        groups = bank.begin_stage()
        with torch.no_grad():
            for p in groups["prompt"] + groups["adapter"]:
                p.add_(0.3 * torch.randn_like(p))
        bank.end_stage(lambda: iter(x.split(16)))
    return bank.eval(), data


def test_descriptor_decomposition():
    """R(H) = 1 (x) mean + deviations, and the deviations of equal segments sum to zero."""
    h = torch.randn(3, 8, 5)
    deviation = segment_descriptor(h, 4).view(3, 4, 5) - h.mean(1, keepdim=True)
    assert deviation.sum(1).abs().max() < 1e-5


def test_displacement():
    """z_c - mu_j = v_j(H) + R(p_c - p_j), which vanishes for the paired adapter."""
    bank, data = make_bank("centered")
    h, c, p = data[0], 2, bank.prompts.effective(8).detach()
    z = segment_descriptor(h + p[c], 4)
    for j in range(4):
        v = segment_descriptor(h, 4) - segment_descriptor(data[j], 4).mean(0)
        assert torch.allclose(z - bank.subspaces[j].mean, v + segment_descriptor((p[c] - p[j])[None], 4), atol=1e-4)


@pytest.mark.parametrize("kind", ["centered", "whitened"])
def test_residual_score(kind):
    x = torch.randn(200, 12) @ torch.randn(12, 12)
    s = Subspace.fit(lambda: iter(x.split(50)), 4, kind)
    assert torch.allclose(s.basis.T @ s.basis, torch.eye(s.basis.shape[1]), atol=1e-5)
    q = x - s.mean if kind == "centered" else x * s.scale
    expected = (q - q @ s.basis @ s.basis.T).square().sum(1) / (q.square().sum(1) + s.eps)
    assert torch.allclose(s.score(x), expected, atol=1e-4)


def test_fusion_weights():
    w = fusion_weights(torch.tensor([[0.3, 0.1, 0.2, 0.9]]), 2, 10.0)
    assert torch.allclose(w, torch.tensor([[0, 0.7311, 0.2689, 0]]), atol=1e-4)


def test_residual_fusion():
    """sum_j w_j A_j(H_c) = H_c + sum_j w_j alpha_j psi_j(H_c)."""
    bank, data = make_bank()
    c, w = bank.retrieve(data[0])
    prompted = bank.prompts(data[0], c)
    expected = prompted + sum(w[:, j, None, None] * (bank.adapters[j](prompted) - prompted) for j in range(4))
    assert torch.allclose(bank.fuse_features(data[0]), expected, atol=1e-4)


def test_selector_is_incremental():
    """Accumulated sums give the ridge solution on all stages, and the selector ignores token order."""
    bank, data = make_bank()
    u = torch.cat([bank.selector.feature(x.mean(1)) for x in data])
    y = torch.eye(4, dtype=torch.float64).repeat_interleave(40, 0)
    weight = torch.linalg.solve(u.T @ u + torch.eye(64, dtype=torch.float64), u.T @ y)
    assert torch.allclose(bank.selector.weight, weight, atol=1e-7)
    assert (bank.select_prompt(data[2]) == bank.select_prompt(data[2].flip(1))).all()


def test_only_new_pair_trains():
    bank, _ = make_bank(stages=2)
    groups = bank.begin_stage()
    assert {id(p) for p in bank.parameters() if p.requires_grad} == {id(p) for g in groups.values() for p in g}
    assert all(torch.equal(a, b) for a, b in zip(bank.adapters[1].state_dict().values(), bank.adapters[2].state_dict().values()))


def test_retrieval_weights():
    bank, data = make_bank()
    weights = bank.retrieve(data[0])[1]
    assert torch.allclose(weights.sum(1), torch.ones(40), atol=1e-5) and ((weights > 0).sum(1) <= bank.top_k).all()


def test_blurry_stream():
    records = [f"{g}_{i}" for g in range(4) for i in range(500)]
    group = lambda r: int(r.split("_")[0])
    stages = blurry_stream(records, group, [2, 0, 3, 1], seed=42)
    assert sorted(sum(stages, [])) == sorted(records) and stages == blurry_stream(records, group, [2, 0, 3, 1], seed=42)
    moved = [np.mean([group(r) != g for r in stages[t]]) for t, g in enumerate([2, 0, 3, 1])]
    kept = [sum(group(r) == g for r in stages[t]) / 500 for t, g in enumerate([2, 0, 3, 1])]
    assert sum(k == 1 for k in kept) == 2 and all(0.6 < k < 0.8 for k in kept if k < 1) and max(moved) > 0
    assert [len(s) for s in offline_stream(records, group, [2, 0, 3, 1])] == [500] * 4


def test_blurry_class_stream():
    labels = [c for c in range(12) for _ in range(50)]
    stages, exclusive, recurring = blurry_class_stream(labels, 12, 4, seed=42)
    assert sorted(sum(stages, [])) == list(range(600))
    assert [len(c) for c in exclusive] == [2] * 4 and [len(c) for c in recurring] == [1] * 4
    for t in range(4):  # exclusive classes never leave their stage
        assert not {labels[i] for s in stages[:t] + stages[t + 1:] for i in s} & set(exclusive[t])


def test_performance_matrix():
    m = PerformanceMatrix(3, test_sizes=[1, 1, 2])
    for t, row in enumerate([[0.8], [0.9, 0.6], [0.7, 0.6, 0.5]]):
        m.record(t, row)
    assert m.final() == pytest.approx(0.575) and m.anytime() == pytest.approx((0.8 + 0.75 + 0.575) / 3)
    assert m.forgetting() == pytest.approx(0.1)


def test_task_metrics():
    assert edit_distance_at([[1, 2, 3, 4], [1, 2, 9, 4]], [1, 2, 9, 9], steps=4) == pytest.approx(0.25)
    assert violation_f1([0.1, 0.9, 0.2, 0.8], [0, 0, 1, 1]) == pytest.approx(0.5)
    assert retrieval_map([[0.1, 0.2, 0.3]], [1], [1, 0, 1]) == pytest.approx((1 + 2 / 3) / 2)
    assert topk_recall([[3, 2, 1], [1, 2, 3], [3, 2, 1]], [0, 0, 1], k=2) == pytest.approx(0.75)


def test_readout_is_order_free():
    x, y = random_relu_features(torch.randn(60, 5, 8), 32), torch.eye(3)[torch.randint(3, (60,))]
    a, b = ClosedFormReadout(), ClosedFormReadout()
    a.observe(x, y)
    for part in reversed(list(zip(x.split(20), y.split(20)))):
        b.observe(*part)
    a.solve(), b.solve()
    assert torch.allclose(a(x), b(x), atol=1e-8)


@pytest.mark.parametrize("kind,protocol,fusion", [("clip", "general", "features"), ("frame", "offline", "features"),
                                                  ("retrieval", "general", "features"), ("criteria", "offline", "predictions")])
def test_training_runs(kind, protocol, fusion):
    """Two groups of synthetic clips, learned in sequence, have to be solved at the end."""
    torch.manual_seed(0)
    centers = 3 * torch.randn(4, 16)
    label = torch.arange(4).repeat(40)
    tokens = centers[label][:, None] + torch.randn(160, 8, 16)
    target = {"frame": label[:, None].expand(-1, 8), "criteria": torch.stack([label % 2, label // 2], 1).float()}.get(kind, label)
    data = {"tokens": tokens.numpy(), "target": target.numpy(), "group": (label // 2).numpy()}
    bank = HiKeR(16, rank=3, bottleneck=8, score="centered", selector_features=64, selector_ridge=1.0)
    task = FeatureTask(bank, data, data, kind, 2 if kind == "criteria" else 4, 1e-2, 16, protocol, 0, fusion, "cpu")
    result = run(task, bank, 20, log=lambda *_, **__: None)
    assert result.values[-1, -1] > 0.9 and np.isfinite(result.final())
