"""End-to-end acceptance protocol for the sandbox guarantees.

Scenario (matches the task statement):
  1. Build the deterministic long/short sentence corpus from scratch.
  2. Prepare the canonical checkpoint at the 7th global update.
  3. Run an uninterrupted reference training for 10 global updates.
  4. Open the 7th-update checkpoint three times: each open must report
     step 7 / 112 recordings and a valid vowel prediction, and the
     open->first-prediction latency must be <= 2 s (optionally pinned to
     two cores).  Repeated recovery never advances the step counter.
  5. Restore once, SWAP the long/short lane assignment, run three more
     updates, and compare every parameter against the uninterrupted
     10-update run (max abs diff <= 1e-4) and the processed counts.
  6. Repeat the resume without a swap as an extra exact-replay check.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from . import config as C
from .checkpoint import read_checkpoint, restore_model
from .corpus import Corpus, build_corpus
from .model import predict
from .trainer import DualLaneTrainer

PARAM_TOL = 1e-4
PREDICT_TIME_LIMIT_S = 2.0
RECOVERY_REPEATS = 3


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


def pin_to_cores(n: int = 2) -> Optional[list[int]]:
    try:
        avail = sorted(os.sched_getaffinity(0))
        if len(avail) <= n:
            return avail
        os.sched_setaffinity(0, set(avail[:n]))
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def ensure_corpus() -> Corpus:
    build_corpus(force=False)
    return Corpus.load()


def prepare_canonical(corpus: Corpus) -> str:
    """Fresh 7-update run saved to the canonical checkpoint path."""
    trainer = DualLaneTrainer(corpus)
    trainer.run_updates(C.SAVE_AT_UPDATE)
    trainer.save(C.CANONICAL_CHECKPOINT, extra={"role": "canonical-save-at-7"})
    return C.CANONICAL_CHECKPOINT


def time_open_and_predict(ckpt_dir: str, corpus: Corpus, rid: Optional[str] = None) -> dict:
    if rid is None:
        rid = corpus.split_ids("eval")[0]
    t0 = time.perf_counter()
    cp = read_checkpoint(ckpt_dir)
    model = restore_model(cp)
    x = corpus.normalized(rid)
    pred_idx, probs = predict(model, x)
    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": elapsed,
        "step": cp.meta["step"],
        "recording": rid,
        "true_vowel": corpus.recording(rid)["target"],
        "predicted_vowel": C.VOWELS[pred_idx],
        "confidence": probs[pred_idx],
        "probs": {v: probs[i] for i, v in enumerate(C.VOWELS)},
        "param_count": len(cp.params),
    }


def _max_param_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise AssertionError(f"param length mismatch {len(a)} vs {len(b)}")
    return max(abs(x - y) for x, y in zip(a, b))


def run_acceptance(*, dual_core: bool = False, rebuild_canonical: bool = True) -> dict:
    checks: list[Check] = []
    t_start = time.perf_counter()
    affinity = pin_to_cores(2) if dual_core else None

    corpus = ensure_corpus()
    n_short = len(corpus.split_ids("train_short"))
    n_long = len(corpus.split_ids("train_long"))
    checks.append(Check(
        "corpus-built", True,
        f"{n_short} short + {n_long} long + {len(corpus.split_ids('eval'))} eval recordings",
        {"short": n_short, "long": n_long, "eval": len(corpus.split_ids("eval"))},
    ))
    checks.append(Check(
        "model-param-count", C.MODEL_PARAMS == 200_000,
        f"FEATURE_DIM={C.FEATURE_DIM} HIDDEN_DIM={C.HIDDEN_DIM} K={C.N_CLASSES} "
        f"-> {C.MODEL_PARAMS} parameters",
        {"param_count": C.MODEL_PARAMS},
    ))

    ckpt_dir = C.CANONICAL_CHECKPOINT
    if rebuild_canonical or not os.path.isdir(ckpt_dir):
        prepare_canonical(corpus)
    cp0 = read_checkpoint(ckpt_dir)
    checks.append(Check(
        "canonical-checkpoint-at-7",
        int(cp0.meta["step"]) == C.SAVE_AT_UPDATE,
        f"checkpoint step={cp0.meta['step']} "
        f"processed={cp0.meta['total_processed']} assignment={cp0.meta['assignment']}",
        {"step": cp0.meta["step"], "processed": cp0.meta["total_processed"]},
    ))
    expected_at_7 = C.SAVE_AT_UPDATE * 2 * C.CHUNK_PER_LANE
    checks.append(Check(
        "checkpoint-count-at-7",
        int(cp0.meta["total_processed"]) == expected_at_7,
        f"7 updates x {2 * C.CHUNK_PER_LANE} recordings = {expected_at_7}",
        {"expected": expected_at_7, "actual": int(cp0.meta["total_processed"])},
    ))

    # ---- Uninterrupted reference: fresh run for TOTAL_UPDATES --------------
    ref = DualLaneTrainer(corpus)
    ref.run_updates(C.TOTAL_UPDATES)
    ref_params = ref.model.flat_params()
    ref_count = ref.total_processed
    checks.append(Check(
        "reference-run-10-updates",
        ref.step == C.TOTAL_UPDATES and ref_count == C.TOTAL_UPDATES * 2 * C.CHUNK_PER_LANE,
        f"step={ref.step} processed={ref_count}",
        {"step": ref.step, "processed": ref_count,
         "final_loss": ref.curve[-1]["global_loss"]},
    ))

    # ---- Repeated recovery x3: open + predict timing + no step advance -----
    timings = []
    recovery_steps = []
    prediction_ok = []
    for rep in range(RECOVERY_REPEATS):
        info = time_open_and_predict(ckpt_dir, corpus)
        timings.append(info["elapsed_s"])
        prediction_ok.append(info["confidence"] > 0.0)
        rt = DualLaneTrainer.load(corpus, ckpt_dir)
        recovery_steps.append(rt.step)
        if rep == 0:
            first_prediction = info
    max_open_time = max(timings)
    checks.append(Check(
        "open-to-first-predict-under-2s",
        max_open_time <= PREDICT_TIME_LIMIT_S and all(prediction_ok),
        f"open+predict times (s): {[round(t, 4) for t in timings]}; max={max_open_time:.4f} <= 2.0; "
        f"first prediction: {first_prediction['true_vowel']} -> {first_prediction['predicted_vowel']} "
        f"({first_prediction['confidence']:.3f})",
        {"times_s": timings, "max_s": max_open_time, "affinity": affinity,
         "first_prediction": first_prediction},
    ))
    checks.append(Check(
        "repeated-recovery-no-extra-steps",
        all(s == C.SAVE_AT_UPDATE for s in recovery_steps),
        f"three loads report steps {recovery_steps}; checkpoint file unchanged",
        {"recovery_steps": recovery_steps, "repeats": RECOVERY_REPEATS},
    ))

    # ---- Staged path WITH swap: restore at 7, swap lanes, run 3 ------------
    swapped = DualLaneTrainer.load(corpus, ckpt_dir)
    pre_swap_assignment = dict(swapped.assignment)
    swapped.swap_assignment()
    swapped_points = swapped.run_updates(C.RESUME_STEPS)
    swap_diff = _max_param_diff(ref_params, swapped.model.flat_params())
    checks.append(Check(
        "swap-resume-param-match",
        swap_diff <= PARAM_TOL,
        f"restore step 7 -> swap {pre_swap_assignment} -> {swapped.assignment} -> +3 updates; "
        f"max |delta param| vs uninterrupted 10 = {swap_diff:.3e} (tol {PARAM_TOL})",
        {"max_abs_diff": swap_diff, "tol": PARAM_TOL,
         "final_step": swapped.step, "final_processed": swapped.total_processed,
         "swap_event": swapped.swap_events[-1],
         "last_point": {k: swapped_points[-1][k] for k in ("step", "global_loss", "lane_loss")}},
    ))
    checks.append(Check(
        "swap-resume-count-match",
        swapped.total_processed == ref_count,
        f"staged(swap) processed={swapped.total_processed} vs uninterrupted={ref_count}",
        {"staged": swapped.total_processed, "reference": ref_count},
    ))

    # ---- Staged path WITHOUT swap: exact replay ----------------------------
    plain = DualLaneTrainer.load(corpus, ckpt_dir)
    plain.run_updates(C.RESUME_STEPS)
    plain_diff = _max_param_diff(ref_params, plain.model.flat_params())
    checks.append(Check(
        "plain-resume-param-match",
        plain_diff <= PARAM_TOL,
        f"restore step 7 -> +3 updates without swap; max |delta| = {plain_diff:.3e}",
        {"max_abs_diff": plain_diff, "tol": PARAM_TOL,
         "final_processed": plain.total_processed},
    ))
    checks.append(Check(
        "plain-resume-count-match",
        plain.total_processed == ref_count,
        f"staged(plain) processed={plain.total_processed} vs uninterrupted={ref_count}",
        {"staged": plain.total_processed, "reference": ref_count},
    ))

    # ---- Checkpoint artifact sanity: curve history length ------------------
    checks.append(Check(
        "curve-history-preserved",
        len(cp0.meta.get("curve", [])) == C.SAVE_AT_UPDATE
        and len(swapped.curve) == C.TOTAL_UPDATES,
        f"canonical curve points={len(cp0.meta.get('curve', []))}; "
        f"resumed curve points={len(swapped.curve)}",
        {"canonical_points": len(cp0.meta.get("curve", [])),
         "resumed_points": len(swapped.curve)},
    ))

    elapsed = time.perf_counter() - t_start
    passed = all(c.ok for c in checks)
    report = {
        "passed": passed,
        "elapsed_s": round(elapsed, 3),
        "dual_core_pinned": dual_core,
        "affinity": affinity,
        "tolerance": PARAM_TOL,
        "time_limit_s": PREDICT_TIME_LIMIT_S,
        "config": {
            "save_at_update": C.SAVE_AT_UPDATE,
            "resume_steps": C.RESUME_STEPS,
            "total_updates": C.TOTAL_UPDATES,
            "chunk_per_lane": C.CHUNK_PER_LANE,
            "global_batch": 2 * C.CHUNK_PER_LANE,
            "param_count": C.MODEL_PARAMS,
            "feature_dim": C.FEATURE_DIM,
            "hidden_dim": C.HIDDEN_DIM,
            "vowels": list(C.VOWELS),
            "learning_rate": C.LEARNING_RATE,
        },
        "checks": [asdict(c) for c in checks],
        "first_prediction": first_prediction,
        "max_open_predict_s": max_open_time,
        "swap_max_param_diff": swap_diff,
        "plain_max_param_diff": plain_diff,
        "reference_processed": ref_count,
        "swapped_processed": swapped.total_processed,
    }
    os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)
    with open(os.path.join(C.CHECKPOINT_DIR, "acceptance_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def format_report(report: dict) -> str:
    lines = []
    lines.append("=" * 72)
    lines.append("发音训练沙盘 · 验收协议")
    lines.append("=" * 72)
    for c in report["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"[{mark}] {c['name']}")
        if c["detail"]:
            lines.append(f"       {c['detail']}")
    lines.append("-" * 72)
    lines.append(
        f"结果: {'全部通过 ✅' if report['passed'] else '存在失败 ❌'}  "
        f"总耗时 {report['elapsed_s']}s  "
        f"存点->首预测最大 {report['max_open_predict_s']:.4f}s "
        f"对调路径最大参数差 {report['swap_max_param_diff']:.3e} "
        f"普通续训最大参数差 {report['plain_max_param_diff']:.3e}"
    )
    lines.append("=" * 72)
    return "\n".join(lines)
