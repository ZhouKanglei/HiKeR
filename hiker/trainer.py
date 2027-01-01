"""Stage loop shared by all tasks."""
import time

import numpy as np
import torch

from .metrics import PerformanceMatrix


class Task:
    """What a task has to provide. See tasks/skill.py for a complete example."""

    lower_is_better = False

    def stages(self):
        """Number of stages T."""
        raise NotImplementedError

    def test_sizes(self):
        """Test set sizes for the stage weights, or None for equal weights."""
        return None

    def begin_stage(self, t, groups):
        """Build the optimizers. groups = {"prompt": [...], "adapter": [...]} are the new bank parameters."""
        raise NotImplementedError

    def train_batches(self, t):
        raise NotImplementedError

    def train_step(self, batch):
        """One optimizer update. Call self.bank(tokens) for every input clip."""
        raise NotImplementedError

    def references(self, t):
        """Callable that yields reference tokens [B, L, d] of stage t for the adapter subspace."""
        raise NotImplementedError

    def selector_references(self, t):
        return None

    def end_stage(self, t):
        pass

    def evaluate(self, t, j):
        """Score of the model after stage t on the test set of stage j."""
        raise NotImplementedError


def run(task, bank, epochs, log=print):
    """Train all stages and return the PerformanceMatrix."""
    total = task.stages()
    matrix = PerformanceMatrix(total, task.test_sizes(), task.lower_is_better)
    for t in range(total):
        start = time.time()
        task.begin_stage(t, bank.begin_stage())
        bank.train()
        for _ in range(epochs):
            for batch in task.train_batches(t):
                task.train_step(batch)
        bank.end_stage(task.references(t), task.selector_references(t))
        task.end_stage(t)
        bank.eval()
        with torch.no_grad():
            matrix.record(t, [task.evaluate(t, j) for j in range(t + 1)])
        log(f"stage {t + 1}/{total}  {100 * matrix.average(t):.2f}  ({time.time() - start:.0f} s)", flush=True)
    return matrix


def summary(matrix, decimals=2):
    """Final, anytime, and forgetting in percent."""
    return {k: round(100 * getattr(matrix, k)(), decimals) for k in ("final", "anytime", "forgetting")}


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
