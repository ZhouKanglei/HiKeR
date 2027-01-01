"""Stage assignment of training records for the offline and general continual learning protocols."""
import hashlib
import random

import torch


def stage_order(groups, seed):
    """Seeded order in which the activity groups arrive."""
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    return order


def offline_stream(records, group_of, order):
    """Disjoint stages: every record stays in the stage of its group."""
    return [[r for r in records if group_of(r) == g] for g in order]


def _hash(seed, *parts):
    return hashlib.sha256("\x1f".join(map(str, (seed, *parts))).encode()).digest()


def _integer(seed, *parts):
    return int.from_bytes(_hash(seed, *parts)[:8], "big")


def blurry_stream(records, group_of, order, seed, key_of=str, move=0.3):
    """General CL on EgoExoLearn. floor(T / 2) groups keep all records in their own stage. A record of another group
    moves to a uniformly chosen alternative stage with probability `move`. Every decision is a hash of (seed, record)."""
    ranked = sorted(order, key=lambda g: _hash(seed, "unit", g))
    recurring, seen = set(ranked[len(ranked) // 2:]), {}
    stages = {g: [] for g in order}
    for record in records:
        home = group_of(record)
        if home not in stages:
            continue
        key = str(key_of(record))
        seen[key] = seen.get(key, 0) + 1
        key = key if seen[key] == 1 else f"{key}#occurrence={seen[key]}"
        stage = home
        if home in recurring and _integer(seed, "move/v1", key) / 2 ** 64 < move:
            others = [g for g in order if g != home]
            stage = others[_integer(seed, "destination/v1", key) % len(others)]
        stages[stage].append((_hash(seed, "within-session/v1", key), record))
    return [[r for _, r in sorted(stages[g], key=lambda x: x[0])] for g in order]


def blurry_class_stream(labels, num_classes, stages, seed, disjoint=90, move=10):
    """General CL on EgoExo-Fitness (Si-Blurry). `disjoint` percent of the classes, rounded down to a multiple of the
    stage count, are exclusive to one stage. `move` percent of the records of the remaining classes are pooled, shuffled,
    and redistributed evenly. Returns (record indices per stage, exclusive classes per stage, recurring classes per stage)."""
    g = torch.Generator().manual_seed(seed)
    count = num_classes * disjoint // 100 // stages * stages
    order = torch.randperm(num_classes, generator=g)
    exclusive = order[:count].reshape(stages, -1).tolist()
    recurring = order[count:].reshape(stages, -1).tolist()
    fixed = [[i for i, y in enumerate(labels) if y in set(c)] for c in exclusive]
    blurry = [[i for i, y in enumerate(labels) if y in set(c)] for c in recurring]
    pool = []
    for t in range(stages):
        cut = len(blurry[t]) * move // 100
        pool, blurry[t] = pool + blurry[t][:cut], blurry[t][cut:]
    pool = [pool[i] for i in torch.randperm(len(pool), generator=g).tolist()]
    share, result = len(pool) // stages, []
    for t in range(stages):
        index = fixed[t] + blurry[t] + pool[t * share:(t + 1) * share]
        result.append([index[i] for i in torch.randperm(len(index), generator=g).tolist()])
    return result, exclusive, recurring
