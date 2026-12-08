"""200,000-parameter MLP vowel classifier (195 -> 995 tanh -> 5 softmax).

Parameter layout (flat, row-major) is fixed and used by checkpoints:
  W1: H*F = 194,025 | b1: H = 995 | W2: K*H = 4,975 | b2: K = 5
  total = 200,000 exactly.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import config as C


def param_layout() -> tuple[tuple[str, int, int], ...]:
    return (
        ("W1", C.HIDDEN_DIM, C.FEATURE_DIM),
        ("b1", C.HIDDEN_DIM, 1),
        ("W2", C.N_CLASSES, C.HIDDEN_DIM),
        ("b2", C.N_CLASSES, 1),
    )


class MLP:
    def __init__(self, seed: int = C.SEED):
        rng = random.Random(seed)
        f, h, k = C.FEATURE_DIM, C.HIDDEN_DIM, C.N_CLASSES
        lim1 = math.sqrt(6.0 / (f + h))
        self.W1 = [[rng.uniform(-lim1, lim1) for _ in range(f)] for _ in range(h)]
        self.b1 = [0.0] * h
        lim2 = math.sqrt(6.0 / (h + k))
        self.W2 = [[rng.uniform(-lim2, lim2) for _ in range(h)] for _ in range(k)]
        self.b2 = [0.0] * k

    def param_count(self) -> int:
        return (
            sum(len(row) for row in self.W1) + len(self.b1)
            + sum(len(row) for row in self.W2) + len(self.b2)
        )

    def flat_params(self) -> list[float]:
        out: list[float] = []
        for row in self.W1:
            out.extend(row)
        out.extend(self.b1)
        for row in self.W2:
            out.extend(row)
        out.extend(self.b2)
        return out

    def set_flat_params(self, p: list[float]) -> None:
        f, h, k = C.FEATURE_DIM, C.HIDDEN_DIM, C.N_CLASSES
        pos = 0
        for j in range(h):
            self.W1[j] = p[pos:pos + f]
            pos += f
        self.b1 = p[pos:pos + h]
        pos += h
        for kk in range(k):
            self.W2[kk] = p[pos:pos + h]
            pos += h
        self.b2 = p[pos:pos + k]
        pos += k
        assert pos == C.MODEL_PARAMS, (pos, C.MODEL_PARAMS)


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def forward_hidden(model: MLP, x: list[float]) -> tuple[list[float], list[float]]:
    h = [0.0] * C.HIDDEN_DIM
    for j in range(C.HIDDEN_DIM):
        row = model.W1[j]
        acc = model.b1[j]
        for i in range(C.FEATURE_DIM):
            acc += x[i] * row[i]
        h[j] = math.tanh(acc)
    logits = [0.0] * C.N_CLASSES
    for k in range(C.N_CLASSES):
        row = model.W2[k]
        acc = model.b2[k]
        for j in range(C.HIDDEN_DIM):
            acc += row[j] * h[j]
        logits[k] = acc
    return logits, h


def predict_proba(model: MLP, x: list[float]) -> list[float]:
    logits, _ = forward_hidden(model, x)
    return softmax(logits)


def predict(model: MLP, x: list[float]) -> tuple[int, list[float]]:
    probs = predict_proba(model, x)
    best = 0
    for k in range(1, C.N_CLASSES):
        if probs[k] > probs[best]:
            best = k
    return best, probs


def new_gradients() -> tuple[list[list[float]], list[float], list[list[float]], list[float]]:
    h, f, k = C.HIDDEN_DIM, C.FEATURE_DIM, C.N_CLASSES
    return (
        [[0.0] * f for _ in range(h)],
        [0.0] * h,
        [[0.0] * h for _ in range(k)],
        [0.0] * k,
    )


def accumulate_example(
    model: MLP,
    x: list[float],
    y: int,
    grads: tuple[list[list[float]], list[float], list[list[float]], list[float]],
) -> float:
    """Accumulate SUM gradients of cross-entropy over one example.

    Returns ``(cross_entropy, predicted_class)``.
    """
    gw1, gb1, gw2, gb2 = grads
    logits, h = forward_hidden(model, x)
    probs = softmax(logits)
    ce = -math.log(max(probs[y], 1e-12))
    pred = 0
    for k in range(1, C.N_CLASSES):
        if probs[k] > probs[pred]:
            pred = k
    d = [probs[k] - (1.0 if k == y else 0.0) for k in range(C.N_CLASSES)]

    for k in range(C.N_CLASSES):
        dk = d[k]
        gb2[k] += dk
        grow = gw2[k]
        wrow = model.W2[k]
        for j in range(C.HIDDEN_DIM):
            grow[j] += dk * h[j]

    for j in range(C.HIDDEN_DIM):
        s = 0.0
        for k in range(C.N_CLASSES):
            s += d[k] * model.W2[k][j]
        pre = s * (1.0 - h[j] * h[j])
        gb1[j] += pre
        grow = gw1[j]
        wrow = model.W1[j]
        for i in range(C.FEATURE_DIM):
            grow[i] += pre * x[i]
    return ce, pred


@dataclass
class AdamState:
    m: list[float]
    v: list[float]
    t: int = 0

    @classmethod
    def fresh(cls) -> "AdamState":
        return cls([0.0] * C.MODEL_PARAMS, [0.0] * C.MODEL_PARAMS, 0)


def _grad_flat(grads, n: int) -> list[float]:
    gw1, gb1, gw2, gb2 = grads
    g: list[float] = []
    inv = 1.0 / n
    for row in gw1:
        g.extend(v * inv for v in row)
    g.extend(v * inv for v in gb1)
    for row in gw2:
        g.extend(v * inv for v in row)
    g.extend(v * inv for v in gb2)
    assert len(g) == C.MODEL_PARAMS
    norm = math.sqrt(sum(v * v for v in g))
    if norm > C.GRAD_CLIP_NORM and norm > 0:
        scale = C.GRAD_CLIP_NORM / norm
        g = [v * scale for v in g]
    return g


def adam_step(model: MLP, grads, n_examples: int, opt: AdamState) -> None:
    g = _grad_flat(grads, n_examples)
    opt.t += 1
    t = opt.t
    b1 = C.ADAM_BETA1
    b2 = C.ADAM_BETA2
    lr = C.LEARNING_RATE
    eps = C.ADAM_EPS
    p = model.flat_params()
    bc1 = 1.0 - b1 ** t
    bc2 = 1.0 - b2 ** t
    m, v = opt.m, opt.v
    for i in range(C.MODEL_PARAMS):
        gi = g[i]
        mi = b1 * m[i] + (1.0 - b1) * gi
        vi = b2 * v[i] + (1.0 - b2) * gi * gi
        m[i] = mi
        v[i] = vi
        mhat = mi / bc1
        vhat = vi / bc2
        p[i] -= lr * mhat / (math.sqrt(vhat) + eps)
    model.set_flat_params(p)
