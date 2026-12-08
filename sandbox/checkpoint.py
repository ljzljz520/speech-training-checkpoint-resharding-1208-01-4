"""Checkpoint format: a directory with JSON metadata plus raw float64 blobs.

  <path>/meta.json    step, cursors, assignment, curve, config, counts
  <path>/params.f64   200_000 model parameters (flat layout)
  <path>/adam.f64     400_000 Adam moments (m then v, each 200_000)

Float64 binary round-trips every bit, so resume replays the same
arithmetic as an uninterrupted run.
"""

from __future__ import annotations

import json
import os
from array import array
from dataclasses import dataclass

from . import config as C
from .model import AdamState, MLP


@dataclass
class Checkpoint:
    meta: dict
    params: list[float]
    adam_m: list[float]
    adam_v: list[float]

    def adam_state(self) -> AdamState:
        return AdamState(m=list(self.adam_m), v=list(self.adam_v), t=int(self.meta["adam_t"]))


def _write_f64(path: str, values) -> None:
    arr = array("d", values)
    with open(path, "wb") as f:
        f.write(arr.tobytes())


def _read_f64(path: str) -> list[float]:
    arr = array("d")
    with open(path, "rb") as f:
        arr.frombytes(f.read())
    return list(arr)


def write_checkpoint(
    path: str,
    *,
    meta: dict,
    model: MLP,
    opt: AdamState,
) -> None:
    os.makedirs(path, exist_ok=True)
    meta = dict(meta)
    meta.setdefault("schema", "pronunciation-sandbox-checkpoint/1")
    meta["param_count"] = C.MODEL_PARAMS
    meta["feature_dim"] = C.FEATURE_DIM
    meta["hidden_dim"] = C.HIDDEN_DIM
    meta["n_classes"] = C.N_CLASSES
    meta["adam_t"] = opt.t
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    _write_f64(os.path.join(path, "params.f64"), model.flat_params())
    _write_f64(os.path.join(path, "adam.f64"), list(opt.m) + list(opt.v))


def read_checkpoint(path: str) -> Checkpoint:
    meta_path = os.path.join(path, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    params = _read_f64(os.path.join(path, "params.f64"))
    adam_all = _read_f64(os.path.join(path, "adam.f64"))
    p = C.MODEL_PARAMS
    if len(params) != p:
        raise RuntimeError(f"params size {len(params)} != {p} in {path}")
    if len(adam_all) != 2 * p:
        raise RuntimeError(f"adam blob size {len(adam_all)} != {2 * p} in {path}")
    return Checkpoint(meta=meta, params=params,
                      adam_m=adam_all[:p], adam_v=adam_all[p:])


def restore_model(cp: Checkpoint) -> MLP:
    model = MLP(seed=C.SEED)
    model.set_flat_params(cp.params)
    return model
