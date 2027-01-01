"""Continual learning summaries and task metrics. All scores are fractions in [0, 1]."""
import numpy as np


class PerformanceMatrix:
    """A[t, j]: score of the model after stage t on the test set of stage j <= t."""

    def __init__(self, stages, test_sizes=None, lower_is_better=False):
        """test_sizes weights stages by test set size (EgoExoLearn). None weights them equally (EgoExo-Fitness)."""
        self.values = np.full((stages, stages), np.nan)
        self.weights = np.ones(stages) if test_sizes is None else np.asarray(test_sizes, float)
        self.lower_is_better = lower_is_better

    def record(self, t, scores):
        self.values[t, :t + 1] = scores

    def average(self, t):
        w = self.weights[:t + 1]
        return float((self.values[t, :t + 1] * w).sum() / w.sum())

    def final(self):
        return self.average(len(self.values) - 1)

    def anytime(self):
        return float(np.mean([self.average(t) for t in range(len(self.values))]))

    def forgetting(self):
        """Mean drop from the best earlier score of a stage to its final score."""
        s = 1 - self.values if self.lower_is_better else self.values
        last = len(s) - 1
        return float(np.mean([np.nanmax(s[j:last, j]) - s[last, j] for j in range(last)])) if last else 0.0


def accuracy(prediction, target):
    return float((np.asarray(prediction) == np.asarray(target)).mean())


def topk_recall(scores, target, k=5):
    """Class-mean top-k recall over the classes present in the targets (action anticipation)."""
    scores, target = np.asarray(scores), np.asarray(target)
    hit = (np.argsort(-scores, 1)[:, :k] == target[:, None]).any(1)
    return float(np.mean([hit[target == c].mean() for c in np.unique(target)]))


def violation_f1(compliance, label, valid=None):
    """F1 of the violation class (criterion execution verification). compliance in [0, 1], label 1 = compliant."""
    p, y = np.asarray(compliance) <= 0.5, np.asarray(label) < 0.5
    v = np.ones_like(y) if valid is None else np.asarray(valid, bool)
    tp, fp, fn = (p & y & v).sum(), (p & ~y & v).sum(), (~p & y & v).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def retrieval_map(distance, query_label, gallery_label, exclude=None):
    """Mean average precision over queries. exclude[q, g] = True removes a gallery item, for example the query itself."""
    query_label, gallery_label, result = np.asarray(query_label), np.asarray(gallery_label), []
    for q, d in enumerate(np.asarray(distance)):
        keep = np.ones(len(d), bool) if exclude is None else ~np.asarray(exclude[q], bool)
        hit = (gallery_label[keep] == query_label[q])[np.argsort(d[keep], kind="stable")]
        if hit.any():
            result.append((np.cumsum(hit)[hit] / (np.flatnonzero(hit) + 1)).mean())
    return float(np.mean(result))


def edit_distance_at(predictions, target, steps=8):
    """ED@Z of one query: lowest normalized edit distance over the sampled sequences [K, Z]."""
    def distance(a, b):
        row = np.arange(len(b) + 1)
        for i, x in enumerate(a, 1):
            diagonal, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
        return row[-1]
    return float(min(distance(list(p)[:steps], list(target)[:steps]) for p in predictions) / steps)
