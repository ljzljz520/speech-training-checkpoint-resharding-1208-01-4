"""Dual-lane trainer with global updates and checkpoint resume.

Two logical training processes (lanes A and B) each consume one
sentence-length corpus (short / long).  At every global update each lane
processes CHUNK_PER_LANE recordings; their summed gradients are combined
and ONE Adam step is taken on the shared 200k-parameter model.

The global gradient is the mean over the whole global batch, so swapping
the corpus binding of the two lanes after a checkpoint exchanges the two
lane curves but leaves the global trajectory (and therefore the resumed
parameters) unchanged up to floating-point order.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import config as C
from .checkpoint import read_checkpoint, write_checkpoint
from .corpus import Corpus
from .model import (
    AdamState,
    MLP,
    accumulate_example,
    adam_step,
    new_gradients,
)

LANE_SPLITS = ("train_short", "train_long")
LANE_NAMES = ("A", "B")


class CorpusExhausted(RuntimeError):
    pass


@dataclass
class Snapshot:
    step: int
    params: list[float]
    adam_m: list[float]
    adam_v: list[float]
    adam_t: int
    curve: list[dict] = field(default_factory=list)


class DualLaneTrainer:
    def __init__(
        self,
        corpus: Corpus,
        *,
        seed: int = C.SEED,
        assignment: Optional[dict[str, str]] = None,
        keep_snapshots: bool = False,
    ):
        self.corpus = corpus
        self.seed = seed
        self.model = MLP(seed=seed)
        self.opt = AdamState.fresh()
        self.step = 0
        self.cursors = {"A": 0, "B": 0}
        self.assignment = assignment or {"A": "train_short", "B": "train_long"}
        self.curve: list[dict] = []
        self.total_processed = 0
        self.swap_events: list[dict] = []
        self.keep_snapshots = keep_snapshots
        self.snapshots: dict[int, Snapshot] = {}
        self._sets: dict[str, list[tuple[str, list[float], int]]] = {
            split: [(rid, corpus.normalized(rid), y) for rid, _f, y in corpus.rows(split)]
            for split in LANE_SPLITS
        }
        self.chunk = C.CHUNK_PER_LANE

    # ------------------------------------------------------------------ state
    def _meta(self, extra: Optional[dict] = None) -> dict:
        meta = {
            "format": "pronunciation-sandbox-checkpoint/1",
            "step": self.step,
            "seed": self.seed,
            "chunk_per_lane": self.chunk,
            "global_batch": 2 * self.chunk,
            "learning_rate": C.LEARNING_RATE,
            "adam_beta1": C.ADAM_BETA1,
            "adam_beta2": C.ADAM_BETA2,
            "adam_eps": C.ADAM_EPS,
            "grad_clip_norm": C.GRAD_CLIP_NORM,
            "cursors": dict(self.cursors),
            "assignment": dict(self.assignment),
            "total_processed": self.total_processed,
            "curve": copy.deepcopy(self.curve),
            "swap_events": copy.deepcopy(self.swap_events),
            "corpus_seed": self.corpus.manifest.get("seed"),
            "vowels": list(C.VOWELS),
        }
        if extra:
            meta.update(extra)
        return meta

    def save(self, path: str, extra: Optional[dict] = None) -> str:
        write_checkpoint(path, meta=self._meta(extra), model=self.model, opt=self.opt)
        return path

    @classmethod
    def load(cls, corpus: Corpus, path: str, *, keep_snapshots: bool = False) -> "DualLaneTrainer":
        cp = read_checkpoint(path)
        meta = cp.meta
        trainer = cls(
            corpus,
            seed=int(meta.get("seed", C.SEED)),
            assignment=dict(meta["assignment"]),
            keep_snapshots=keep_snapshots,
        )
        trainer.model.set_flat_params(cp.params)
        trainer.opt = AdamState(
            m=list(cp.adam_m), v=list(cp.adam_v), t=int(meta.get("adam_t", meta["step"]))
        )
        trainer.step = int(meta["step"])
        trainer.cursors = dict(meta["cursors"])
        trainer.curve = copy.deepcopy(meta.get("curve", []))
        trainer.swap_events = copy.deepcopy(meta.get("swap_events", []))
        trainer.total_processed = int(meta.get("total_processed", trainer.step * 2 * trainer.chunk))
        trainer.chunk = int(meta.get("chunk_per_lane", C.CHUNK_PER_LANE))
        if keep_snapshots and trainer.step > 0:
            trainer.snapshots[trainer.step] = Snapshot(
                step=trainer.step,
                params=list(cp.params),
                adam_m=list(cp.adam_m),
                adam_v=list(cp.adam_v),
                adam_t=trainer.opt.t,
                curve=copy.deepcopy(trainer.curve),
            )
        return trainer

    def take_snapshot(self) -> Snapshot:
        snap = Snapshot(
            step=self.step,
            params=self.model.flat_params(),
            adam_m=list(self.opt.m),
            adam_v=list(self.opt.v),
            adam_t=self.opt.t,
            curve=copy.deepcopy(self.curve),
        )
        if self.keep_snapshots:
            self.snapshots[self.step] = snap
        return snap

    def restore_snapshot(self, snap: Snapshot) -> None:
        self.model.set_flat_params(list(snap.params))
        self.opt = AdamState(m=list(snap.adam_m), v=list(snap.adam_v), t=snap.adam_t)
        self.step = snap.step

    # ------------------------------------------------------------- assignment
    def swap_assignment(self) -> dict[str, str]:
        a = self.assignment["A"]
        b = self.assignment["B"]
        self.assignment = {"A": b, "B": a}
        event = {"at_step": self.step, "from": {"A": a, "B": b}, "to": dict(self.assignment)}
        self.swap_events.append(event)
        return event

    # ----------------------------------------------------------------- train
    def _lane_batch(self, lane: str) -> list[tuple[str, list[float], int]]:
        split = self.assignment[lane]
        rows = self._sets[split]
        start = self.cursors[lane]
        end = start + self.chunk
        if end > len(rows):
            raise CorpusExhausted(
                f"lane {lane} ({split}) needs recordings [{start}:{end}] but corpus has {len(rows)}"
            )
        batch = rows[start:end]
        self.cursors[lane] = end
        return batch

    def run_one_update(self) -> dict:
        grads = new_gradients()
        lane_stats: dict[str, dict] = {}
        total_ce = 0.0
        total_n = 0
        total_correct = 0
        for lane in LANE_NAMES:
            batch = self._lane_batch(lane)
            ce_sum = 0.0
            correct = 0
            for rid, x, y in batch:
                ce, pred = accumulate_example(self.model, x, y, grads)
                ce_sum += ce
                correct += int(pred == y)
            n = len(batch)
            total_ce += ce_sum
            total_n += n
            total_correct += correct
            lane_stats[lane] = {
                "split": self.assignment[lane],
                "loss": ce_sum / n,
                "accuracy": correct / n,
                "n": n,
                "from": self.cursors[lane] - n,
                "to": self.cursors[lane],
            }

        adam_step(self.model, grads, total_n, self.opt)
        self.step += 1
        self.total_processed += total_n
        point = {
            "step": self.step,
            "global_loss": total_ce / total_n,
            "global_accuracy": total_correct / total_n,
            "lane_loss": {lane: lane_stats[lane]["loss"] for lane in LANE_NAMES},
            "lane_accuracy": {lane: lane_stats[lane]["accuracy"] for lane in LANE_NAMES},
            "lane_split": {lane: lane_stats[lane]["split"] for lane in LANE_NAMES},
            "lane_range": {lane: [lane_stats[lane]["from"], lane_stats[lane]["to"]] for lane in LANE_NAMES},
            "processed": self.total_processed,
            "cursors": dict(self.cursors),
            "assignment": dict(self.assignment),
        }
        self.curve.append(point)
        self.take_snapshot()
        return point

    def run_updates(self, n: int, progress: Optional[Callable[[dict], None]] = None) -> list[dict]:
        points = []
        for _ in range(n):
            p = self.run_one_update()
            points.append(p)
            if progress is not None:
                progress(p)
        return points

    # ------------------------------------------------------------------ info
    def summary(self) -> dict:
        return {
            "step": self.step,
            "param_count": self.model.param_count(),
            "total_processed": self.total_processed,
            "cursors": dict(self.cursors),
            "assignment": dict(self.assignment),
            "chunk_per_lane": self.chunk,
            "curve": self.curve,
            "swap_events": self.swap_events,
            "checkpoint_snapshots": sorted(self.snapshots.keys()),
        }
