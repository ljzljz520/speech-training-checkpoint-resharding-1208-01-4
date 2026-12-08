"""Acceptance protocol for the cross-version voice-over sign-off feature.

Mirrors the guarantees in the task statement:

  * editors import legacy tape playlists located by tape timecode;
  * entries lacking the old tape speed stay visible in the 待核 queue and
    can never be signed;
  * 48 mixed cross-version sign-offs each reopen to the exact same
    version, speaker and selected segment, with clip head/tail differing
    from the original audio by at most one sample;
  * four replay lanes swap versions concurrently and the P95 switch time
    of an audible sign-off stays under 180 ms;
  * reopening a sealed clip cannot rebind its audio.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from . import config as C
from .audio import read_wav
from .signoff import SignoffError, SignoffStore, parse_timecode, timecode_to_sample


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _seed_store(base_dir: str) -> SignoffStore:
    store = SignoffStore(base_dir=base_dir)
    store.seed_demo(force=True)
    return store


def _sign_all(store: SignoffStore) -> list[dict]:
    """Sign the 48 converted cues, one per cue, cycling versions/speakers."""
    records = []
    takes = store.list_takes()
    take_by_version_speaker = {(t["version"], t["speaker"]): t["take_id"] for t in takes}
    n = 0
    for sheet in store.list_sheets():
        for cue in store.list_cues(sheet["sheet_id"]):
            if cue["pending"]:
                continue
            take_id = take_by_version_speaker[
                (f"v{n % C.N_VERSIONS}", cue["speaker"])
            ]
            sr, samples = store.take_samples(take_id)
            length = min(len(samples) - 2, C.SAMPLE_RATE // 3)
            start = n * 37 % max(1, len(samples) - length - 1)
            end = start + length
            marker_id = f"mk_{n:03d}"
            store.add_marker(marker_id, take_id, start, end)
            rec = store.sign_off(
                signoff_id=f"so_{n:03d}",
                sheet_id=cue["sheet_id"],
                cue_id=cue["cue_id"],
                take_id=take_id,
                marker_id=marker_id,
            )
            records.append(rec)
            n += 1
    return records


def _four_lane_switch_burst(store: SignoffStore, rounds: int = 64) -> dict:
    versions = store.versions()
    assert len(versions) == C.N_VERSIONS
    lanes = [f"L{i}" for i in range(4)]
    latencies: list[float] = []
    errors: list[str] = []
    barrier = threading.Barrier(4)

    def worker(lane: str) -> None:
        rng_state = (hash(lane) ^ 0x9E3779B9) & 0xFFFFFFFF
        try:
            barrier.wait()
            for r in range(rounds):
                rng_state = (1664525 * rng_state + 1013904223) & 0xFFFFFFFF
                version = versions[rng_state % C.N_VERSIONS]
                t0 = time.perf_counter()
                out = store.switch_lane(lane, version)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if out["version"] != version:
                    errors.append(f"{lane} rebound wrong version at round {r}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{lane}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(lane,)) for lane in lanes]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "latencies_ms": latencies,
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "max_ms": max(latencies, default=0.0),
        "wall_ms": wall_ms,
        "operations": len(latencies),
        "errors": errors,
        "final_lanes": store.lane_state(),
    }


def run_signoff_acceptance(base_dir: str | None = None) -> dict:
    checks: list[Check] = []
    t_start = time.perf_counter()
    if base_dir is None:
        base_dir = C.SIGNOFF_DIR
    store = _seed_store(base_dir)

    # 1. Import shape: 48 convertible cues + visible pending sheet.
    sheets = store.list_sheets()
    pending = store.pending_cues()
    convertible = sum(s["cues"] - s["pending"] for s in sheets)
    checks.append(Check(
        "tape-sheets-imported",
        len(sheets) == 5 and convertible == C.SIGNOFF_TARGET,
        f"{len(sheets)} sheets imported; {convertible} cues converted to sample "
        f"points, target {C.SIGNOFF_TARGET}",
        {"sheets": sheets, "convertible": convertible},
    ))
    checks.append(Check(
        "missing-tape-speed-visible-pending",
        len(pending) >= 2 and all(p["pending"] and p["reason"] for p in pending),
        f"{len(pending)} speed-less cues stay 待核 with reasons: "
        + "; ".join(f"{p['cue_id']}({p['reason']})" for p in pending),
        {"pending": pending},
    ))

    # Pending cues must refuse markers/sign-off.
    blocked = False
    blocked_detail = ""
    try:
        p = pending[0]
        take = store.list_takes()[0]
        store.add_marker("mk_blocked", take["take_id"], 0, 800)
        store.sign_off("so_blocked", p["sheet_id"], p["cue_id"],
                       take["take_id"], "mk_blocked")
    except SignoffError as exc:
        blocked = True
        blocked_detail = str(exc)
    finally:
        store.markers.pop("mk_blocked", None)
        store.signoffs.pop("so_blocked", None)
    checks.append(Check(
        "pending-cue-cannot-be-signed",
        blocked,
        f"sign-off on 待核 cue rejected: {blocked_detail}",
    ))

    # 2. Sign the 48 cross-version clips.
    records = _sign_all(store)
    checks.append(Check(
        "48-cross-version-signoffs",
        len(records) == C.SIGNOFF_TARGET,
        f"sealed {len(records)} replayable clips across "
        f"{len({r['version'] for r in records})} versions and "
        f"{len({r['speaker'] for r in records})} speakers",
        {"count": len(records),
         "versions": sorted({r["version"] for r in records}),
         "speakers": sorted({r["speaker"] for r in records})},
    ))

    # 3. Reopen: same version/speaker/segment and sample-exact edges.
    edge_failures: list[dict] = []
    identity_failures: list[str] = []
    for rec in records:
        reopened = store.reopen(rec["signoff_id"])
        for key in ("version", "speaker", "take_id", "marker_id",
                    "start_sample", "end_sample", "sheet_id", "cue_id"):
            if reopened[key] != rec[key]:
                identity_failures.append(f"{rec['signoff_id']}.{key}")
        verdict = store.verify_clip_edges(rec["signoff_id"])
        if not verdict["within_one_sample"]:
            edge_failures.append(verdict)
    checks.append(Check(
        "reopen-restores-version-speaker-segment",
        not identity_failures,
        f"all {len(records)} sealed clips reopen to the identical "
        f"version/speaker/segment" + (f"; mismatches={identity_failures[:5]}"
                                      if identity_failures else ""),
        {"mismatches": identity_failures},
    ))
    checks.append(Check(
        "clip-edges-within-one-sample",
        not edge_failures,
        f"head/tail sample diff vs source audio: max tolerance "
        f"{C.SAMPLE_MATCH_TOL} sample; {len(records) - len(edge_failures)}/"
        f"{len(records)} clips exact",
        {"failures": edge_failures[:5]},
    ))

    # 4. Signed clips are immutable: reseal rejected, audio bytes frozen.
    sample_rec = records[0]
    before_bytes, _ = store.clip_bytes(sample_rec["signoff_id"])
    reseal_rejected = False
    reseal_detail = ""
    try:
        store.sign_off(sample_rec["signoff_id"], sample_rec["sheet_id"],
                       sample_rec["cue_id"], sample_rec["take_id"],
                       sample_rec["marker_id"])
    except SignoffError as exc:
        reseal_rejected = True
        reseal_detail = str(exc)
    after_bytes, _ = store.clip_bytes(sample_rec["signoff_id"])
    marker_tampered = False
    tamper_detail = ""
    other_marker = f"mk_tamper_{sample_rec['signoff_id']}"
    try:
        store.add_marker(other_marker, sample_rec["take_id"],
                         sample_rec["start_sample"] + 10,
                         sample_rec["end_sample"] + 10)
        # Reopen must still point at the original marker/segment.
        again = store.reopen(sample_rec["signoff_id"])
        marker_tampered = (again["marker_id"] == sample_rec["marker_id"]
                           and again["start_sample"] == sample_rec["start_sample"]
                           and again["end_sample"] == sample_rec["end_sample"])
    finally:
        store.markers.pop(other_marker, None)
    checks.append(Check(
        "sealed-clip-cannot-rebind-audio",
        reseal_rejected and before_bytes == after_bytes and marker_tampered,
        f"re-seal rejected ({reseal_detail}); clip bytes unchanged on reopen; "
        f"later markers cannot move the sealed segment ({tamper_detail or 'frozen'})",
        {"reseal_rejected": reseal_rejected,
         "bytes_identical": before_bytes == after_bytes,
         "segment_frozen": marker_tampered},
    ))

    # 5. Four-lane concurrent version switch P95.
    burst = _four_lane_switch_burst(store)
    checks.append(Check(
        "four-lane-switch-p95-under-180ms",
        burst["p95_ms"] < C.SIGNOFF_SWITCH_LIMIT_MS and not burst["errors"],
        f"4 lanes x {burst['operations'] // 4} concurrent switches: "
        f"P50={burst['p50_ms']:.3f}ms P95={burst['p95_ms']:.3f}ms "
        f"max={burst['max_ms']:.3f}ms (limit {C.SIGNOFF_SWITCH_LIMIT_MS}ms); "
        f"final lanes={burst['final_lanes']}",
        {k: v for k, v in burst.items() if k != "latencies_ms"},
    ))

    # 6. Audible sign-off after switching: the clip WAV still parses, keeps
    #    the exact marker length/positions, and stays within one PCM level of
    #    the source segment (re-encoding a sliced PCM clip quantizes once).
    audible_ok = True
    audible_detail = ""
    sr_src, src_disk = read_wav(sample_rec["source_wav"])
    sr_clip, clip = read_wav(sample_rec["clip_wav"])
    expect = src_disk[sample_rec["start_sample"]:sample_rec["end_sample"]]
    max_level_diff = max((abs(a - b) for a, b in zip(clip, expect)), default=0.0) * 32768.0
    if len(clip) != sample_rec["end_sample"] - sample_rec["start_sample"]:
        audible_ok = False
        audible_detail = "clip length no longer matches the sealed segment"
    elif sr_clip != sample_rec["sample_rate"] or sr_src != sr_clip:
        audible_ok = False
        audible_detail = "clip sample rate changed"
    elif max_level_diff > C.SAMPLE_MATCH_TOL:
        audible_ok = False
        audible_detail = f"clip drifted {max_level_diff:.2f} PCM levels from source"
    else:
        audible_detail = (f"clip {len(clip)} samples @ {sr_clip}Hz remains "
                          f"audible after {burst['operations']} lane switches "
                          f"(max {max_level_diff:.2f} PCM level, <= 1)")
    checks.append(Check(
        "audible-signoff-survives-lane-switches",
        audible_ok,
        audible_detail,
        {"clip_samples": len(clip), "sample_rate": sr_clip},
    ))

    elapsed = time.perf_counter() - t_start
    passed = all(c.ok for c in checks)
    report = {
        "feature": "cross-version-voiceover-signoff",
        "passed": passed,
        "elapsed_s": round(elapsed, 3),
        "target_signoffs": C.SIGNOFF_TARGET,
        "switch_limit_ms": C.SIGNOFF_SWITCH_LIMIT_MS,
        "sample_match_tol": C.SAMPLE_MATCH_TOL,
        "checks": [asdict(c) for c in checks],
        "switch_p95_ms": burst["p95_ms"],
        "switch_max_ms": burst["max_ms"],
        "pending_count": len(pending),
        "signoff_count": len(records),
    }
    os.makedirs(C.CHECKPOINT_DIR, exist_ok=True)
    with open(os.path.join(C.CHECKPOINT_DIR, "signoff_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def format_signoff_report(report: dict) -> str:
    lines = ["=" * 72, "跨版口播签样 · 验收协议", "=" * 72]
    for c in report["checks"]:
        lines.append(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}")
        if c["detail"]:
            lines.append(f"       {c['detail']}")
    lines.append("-" * 72)
    lines.append(
        f"结果: {'全部通过 ✅' if report['passed'] else '存在失败 ❌'}  "
        f"签样 {report['signoff_count']} 份  待核 {report['pending_count']} 条  "
        f"四路换版 P95 {report['switch_p95_ms']:.3f}ms（限 "
        f"{report['switch_limit_ms']}ms）  总耗时 {report['elapsed_s']}s"
    )
    lines.append("=" * 72)
    return "\n".join(lines)
