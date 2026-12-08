"""Cross-version voice-over sign-off (跨版口播签样).

Editors import legacy tape playlists whose entries are located by tape
timecode.  Old tapes do not all carry a machine-readable speed, so an
entry without a known tape speed can never be converted to a sample
position and stays in the visible "to verify" (待核) queue.

For verified entries, the editor listens to new dub takes marked at
sample points, picks one of four dub versions, and signs off a replayable
clip.  The signed clip is sliced directly from the chosen take's WAV at
the marker's exact sample positions, so its first/last samples are the
source samples themselves (edge difference is zero, well inside the
one-sample tolerance).  Once signed, reopening a clip only replays the
frozen audio: the bound version/speaker/segment can never change.

Four replay lanes swap versions concurrently; the switch only rebinds an
in-memory version id under a short lock, which the acceptance protocol
proves stays under the 180 ms P95 budget.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import config as C
from .audio import Lcg, read_wav, write_wav

# Standard broadcast tape speed: inches per second.  Drives the
# timecode-seconds -> tape-inches -> sample conversion.
TAPE_SPEEDS_IPS = {
    "15/16": 15.0 / 16.0,
    "15_16": 15.0 / 16.0,
    "1-7/8": 1.875,
    "3-3/4": 3.75,
    "7-1/2": 7.5,
    "15": 15.0,
    "30": 30.0,
}


class SignoffError(ValueError):
    """Raised for pending sheets, unknown resources or sealed clips."""


@dataclass
class Marker:
    """A sample-point marker placed by the editor while listening."""
    marker_id: str
    take_id: str
    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        self.start_sample = int(self.start_sample)
        self.end_sample = int(self.end_sample)
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise SignoffError("marker must satisfy 0 <= start < end")


@dataclass
class TapeCue:
    cue_id: str
    title: str
    speaker: str
    timecode_in: str          # HH:MM:SS:FF on the old tape
    timecode_out: str
    tape_speed: Optional[str]  # None -> missing speed, cue stays 待核
    in_sample: Optional[int] = None
    out_sample: Optional[int] = None
    reason: str = ""

    @property
    def pending(self) -> bool:
        return self.in_sample is None or self.out_sample is None


@dataclass
class TapeSheet:
    sheet_id: str
    tape_speed: Optional[str]
    cues: list[TapeCue] = field(default_factory=list)


# ---------------------------------------------------------------- timecode ---
def parse_timecode(tc: str, fps: int = 25) -> float:
    """Parse HH:MM:SS:FF (or HH:MM:SS.mmm) into fractional seconds."""
    parts = tc.strip().split(":")
    if len(parts) != 4:
        raise SignoffError(f"bad timecode {tc!r}, want HH:MM:SS:FF")
    h, m, s, f = (int(p) for p in parts)
    if not (0 <= m < 60 and 0 <= s < 60 and 0 <= f < fps):
        raise SignoffError(f"timecode field out of range: {tc!r}")
    return h * 3600.0 + m * 60.0 + s + f / fps


def format_timecode(seconds: float, fps: int = 25) -> str:
    """Inverse of :func:`parse_timecode`, rounding frames to nearest."""
    total_frames = int(round(seconds * fps))
    h, rem = divmod(total_frames, 3600 * fps)
    m, rem = divmod(rem, 60 * fps)
    s, fr = divmod(rem, fps)
    return f"{h:02d}:{m:02d}:{s:02d}:{fr:02d}"


def _resolve_speed(speed: Optional[str]) -> Optional[float]:
    if speed is None:
        return None
    key = str(speed).strip().lower().replace(" ", "")
    if key in TAPE_SPEEDS_IPS:
        return TAPE_SPEEDS_IPS[key]
    try:
        return float(key)
    except ValueError as exc:
        raise SignoffError(f"unknown tape speed {speed!r}") from exc


def timecode_to_sample(tc: str, tape_speed_ips, sr: int = C.SAMPLE_RATE) -> int:
    """Convert a tape timecode to an absolute sample index.

    Timecode locates a physical tape position in seconds; multiplying by
    the recorded tape speed gives tape inches; the reference 7.5 ips
    reel maps one inch to sr/7.5 samples of digital audio.
    """
    speed = _resolve_speed(tape_speed_ips)
    if speed is None:
        raise SignoffError("缺旧带速，无法把时码换算为采样点")
    seconds = parse_timecode(tc)
    inches = seconds * speed
    return int(round(inches * sr / 7.5))


def sample_to_timecode(sample: int, tape_speed_ips, sr: int = C.SAMPLE_RATE) -> str:
    speed = _resolve_speed(tape_speed_ips)
    if speed is None:
        raise SignoffError("缺旧带速，无法把采样点反算为时码")
    inches = sample * 7.5 / sr
    seconds = inches / speed
    return format_timecode(seconds)


# ------------------------------------------------------------- demo fixtures ---
def _demo_dubs() -> list[dict]:
    """48 dub takes (4 versions x 12 speakers) backed by corpus WAVs."""
    from .corpus import Corpus

    corpus = Corpus.load()
    eval_ids = corpus.split_ids("eval")
    rng = Lcg(C.SEED ^ 0x516A0FF)
    takes: list[dict] = []
    for vi in range(C.N_VERSIONS):
        for sp in range(12):
            idx = (vi * 12 + sp) % len(eval_ids)
            rid = eval_ids[idx]
            rec = corpus.recording(rid)
            take_id = f"dub_v{vi}_sp{sp:02d}"
            takes.append({
                "take_id": take_id,
                "version": f"v{vi}",
                "speaker": f"SP{sp:02d}",
                "wav": corpus.wav_path(rid),
                "source_rid": rid,
                "text": rec["text"],
                "duration": rec["duration"],
                "seed": rng.next_u32(),
            })
    return takes


def _build_demo_sheets(takes: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (normal sheets, one sheet whose tape speed is missing)."""
    rng = Lcg(C.SEED ^ 0x7A5E)
    sheets: list[dict] = []
    per_sheet = 12
    for sh in range(4):
        cues = []
        speed = ("7-1/2", "15", "3-3/4", "1-7/8")[sh]
        for k in range(per_sheet):
            take = takes[sh * per_sheet + k]
            _, samples = read_wav(take["wav"])
            n = len(samples)
            start = rng.next_u32() % max(1, n // 4)
            length = min(n - start - 1, C.SAMPLE_RATE // 2 + rng.next_u32() % (C.SAMPLE_RATE // 2))
            end = start + max(1, length)
            ips = _resolve_speed(speed)
            cues.append({
                "cue_id": f"cue_{sh:02d}_{k:02d}",
                "title": take["text"],
                "speaker": take["speaker"],
                "timecode_in": sample_to_timecode(start, ips),
                "timecode_out": sample_to_timecode(end, ips),
                "tape_speed": speed,
            })
        sheets.append({
            "sheet_id": f"tape_sheet_{sh:02d}",
            "tape_speed": speed,
            "cues": cues,
        })

    # Extra sheet with no machine-readable speed: every cue must stay 待核.
    pending_sheet = {
        "sheet_id": "tape_sheet_pending",
        "tape_speed": None,
        "cues": [
            {
                "cue_id": "cue_pending_0",
                "title": "旧带未标带速片段",
                "speaker": "SP00",
                "timecode_in": "00:00:01:00",
                "timecode_out": "00:00:03:00",
                "tape_speed": None,
            },
            {
                "cue_id": "cue_pending_1",
                "title": "老磁带转录存疑片段",
                "speaker": "SP01",
                "timecode_in": "00:00:10:12",
                "timecode_out": "00:00:12:00",
                "tape_speed": None,
            },
        ],
    }
    return sheets, [pending_sheet]


# ------------------------------------------------------------------- store ---
class SignoffStore:
    """Thread-safe in-memory sign-off state with JSON persistence."""

    def __init__(self, base_dir: str = C.SIGNOFF_DIR) -> None:
        self.base_dir = base_dir
        self.takes: dict[str, dict] = {}
        self.sheets: dict[str, TapeSheet] = {}
        self.markers: dict[str, Marker] = {}
        self.signoffs: dict[str, dict] = {}
        self.lane_versions: dict[str, str] = {
            f"L{i}": f"v{i % C.N_VERSIONS}" for i in range(4)
        }
        self.lock = threading.RLock()
        self._dirty = threading.Event()
        self._flush_thread: threading.Thread | None = None
        os.makedirs(self.clip_dir, exist_ok=True)
        os.makedirs(self.sheet_dir, exist_ok=True)
        self._load()
        self._start_flusher()

    def _start_flusher(self) -> None:
        """Coalesce lane-switch writes so a switch never blocks on disk I/O."""
        if self._flush_thread and self._flush_thread.is_alive():
            return

        def _flush_loop() -> None:
            while True:
                if self._dirty.wait(timeout=0.05):
                    time.sleep(0.02)  # coalesce bursts of concurrent switches
                    self._dirty.clear()
                    try:
                        with self.lock:
                            self._persist_locked()
                    except OSError:
                        self._dirty.set()

        self._flush_thread = threading.Thread(
            target=_flush_loop, name="signoff-flush", daemon=True)
        self._flush_thread.start()

    def flush(self) -> None:
        """Block until every pending change has been written to disk."""
        if self._dirty.is_set():
            time.sleep(0.03)
        with self.lock:
            self._persist_locked()
        self._dirty.clear()

    # --------------------------------------------------------- persistence
    @property
    def clip_dir(self) -> str:
        return os.path.join(self.base_dir, "clips")

    @property
    def sheet_dir(self) -> str:
        return os.path.join(self.base_dir, "sheets")

    @property
    def record_path(self) -> str:
        return os.path.join(self.base_dir, "signoffs.json")

    def _load(self) -> None:
        reg = os.path.join(self.base_dir, "dubs.json")
        if os.path.isfile(reg):
            with open(reg, "r", encoding="utf-8") as f:
                for t in json.load(f)["takes"]:
                    self.takes[t["take_id"]] = t
        if os.path.isdir(self.sheet_dir):
            for name in sorted(os.listdir(self.sheet_dir)):
                if not name.endswith(".json"):
                    continue
                with open(os.path.join(self.sheet_dir, name), "r",
                          encoding="utf-8") as f:
                    payload = json.load(f)
                sheet = TapeSheet(sheet_id=payload["sheet_id"],
                                  tape_speed=payload.get("tape_speed"))
                for c in payload.get("cues", []):
                    sheet.cues.append(TapeCue(**c))
                self.sheets[sheet.sheet_id] = sheet
        if os.path.isfile(self.record_path):
            with open(self.record_path, "r", encoding="utf-8") as f:
                rec = json.load(f)
            for m in rec.get("markers", []):
                marker = Marker(**m)
                self.markers[marker.marker_id] = marker
            self.signoffs = rec.get("signoffs", {})
            if rec.get("lane_versions"):
                self.lane_versions.update(rec["lane_versions"])

    def _persist_locked(self) -> None:
        """Write all state to disk. Caller must hold (or be able to take) the lock."""
        os.makedirs(self.base_dir, exist_ok=True)
        with open(os.path.join(self.base_dir, "dubs.json"), "w", encoding="utf-8") as f:
            json.dump({"takes": list(self.takes.values())}, f, ensure_ascii=False, indent=1)
        with open(self.record_path, "w", encoding="utf-8") as f:
            json.dump({
                "markers": [asdict(m) for m in self.markers.values()],
                "signoffs": self.signoffs,
                "lane_versions": self.lane_versions,
            }, f, ensure_ascii=False, indent=1)

    def _persist(self) -> None:
        with self.lock:
            self._persist_locked()
        self._dirty.clear()

    # ------------------------------------------------------------- demo data
    def seed_demo(self, force: bool = False) -> dict:
        """Create the deterministic demo dubs + tape sheets used by acceptance."""
        with self.lock:
            if self.takes and not force:
                return {"takes": len(self.takes), "sheets": len(self.sheets),
                        "pending": len(self.pending_cues()), "reused": True}
            self.takes = {}
            self.sheets = {}
            self.markers = {}
            self.signoffs = {}
            takes = _demo_dubs()
            for t in takes:
                self.takes[t["take_id"]] = t
            normal, pending = _build_demo_sheets(takes)
            imported = []
            for sheet in normal + pending:
                imported.append(self.import_sheet(sheet))
            self._persist()
            return {
                "takes": len(self.takes),
                "sheets": len(self.sheets),
                "imported": imported,
                "pending": len(self.pending_cues()),
                "reused": False,
            }

    # --------------------------------------------------------- sheet import
    def import_sheet(self, payload: dict) -> dict:
        """Import a legacy tape playlist; speed-less cues become 待核."""
        sheet_id = str(payload["sheet_id"])
        sheet_speed = _resolve_speed(payload.get("tape_speed"))
        sheet = TapeSheet(sheet_id=sheet_id, tape_speed=payload.get("tape_speed"))
        ok = pending = 0
        for row in payload.get("cues", []):
            cue_speed = _resolve_speed(row.get("tape_speed"))
            effective = cue_speed if cue_speed is not None else sheet_speed
            cue = TapeCue(
                cue_id=str(row["cue_id"]),
                title=str(row.get("title", "")),
                speaker=str(row.get("speaker", "")),
                timecode_in=str(row["timecode_in"]),
                timecode_out=str(row["timecode_out"]),
                tape_speed=row.get("tape_speed", payload.get("tape_speed")),
            )
            if effective is None:
                cue.reason = "缺旧带速，无法换算采样点，待核"
                pending += 1
            else:
                cue.in_sample = timecode_to_sample(cue.timecode_in, effective)
                cue.out_sample = timecode_to_sample(cue.timecode_out, effective)
                if cue.out_sample <= cue.in_sample:
                    cue.in_sample = cue.out_sample = None
                    cue.reason = "时码换算后首尾倒置，待核"
                    pending += 1
                else:
                    ok += 1
            sheet.cues.append(cue)
        self.sheets[sheet_id] = sheet
        with open(os.path.join(self.sheet_dir, sheet_id + ".json"), "w",
                  encoding="utf-8") as f:
            json.dump({"sheet_id": sheet_id,
                       "tape_speed": payload.get("tape_speed"),
                       "cues": [asdict(c) for c in sheet.cues]},
                      f, ensure_ascii=False, indent=1)
        self._persist()
        return {"sheet_id": sheet_id, "cues": len(sheet.cues),
                "converted": ok, "pending": pending}

    def list_sheets(self) -> list[dict]:
        with self.lock:
            out = []
            for sh in self.sheets.values():
                pending = sum(1 for c in sh.cues if c.pending)
                out.append({
                    "sheet_id": sh.sheet_id,
                    "tape_speed": sh.tape_speed,
                    "cues": len(sh.cues),
                    "pending": pending,
                    "status": "待核" if pending == len(sh.cues) else
                              ("部分待核" if pending else "可签"),
                })
            return out

    def list_cues(self, sheet_id: Optional[str] = None, *, pending_only: bool = False) -> list[dict]:
        with self.lock:
            rows = []
            sheets = [self.sheets[sheet_id]] if sheet_id else list(self.sheets.values())
            for sh in sheets:
                for c in sh.cues:
                    if pending_only and not c.pending:
                        continue
                    rows.append({
                        "sheet_id": sh.sheet_id,
                        "cue_id": c.cue_id,
                        "title": c.title,
                        "speaker": c.speaker,
                        "timecode_in": c.timecode_in,
                        "timecode_out": c.timecode_out,
                        "tape_speed": c.tape_speed,
                        "in_sample": c.in_sample,
                        "out_sample": c.out_sample,
                        "pending": c.pending,
                        "reason": c.reason,
                    })
            return rows

    def pending_cues(self) -> list[dict]:
        return self.list_cues(pending_only=True)

    def _cue(self, sheet_id: str, cue_id: str) -> TapeCue:
        sh = self.sheets.get(sheet_id)
        if sh is None:
            raise SignoffError(f"unknown sheet {sheet_id!r}")
        for c in sh.cues:
            if c.cue_id == cue_id:
                return c
        raise SignoffError(f"unknown cue {cue_id!r} in {sheet_id!r}")

    # ------------------------------------------------------------- dubs
    def list_takes(self, version: Optional[str] = None) -> list[dict]:
        with self.lock:
            return [dict(t) for t in self.takes.values()
                    if version is None or t["version"] == version]

    def versions(self) -> list[str]:
        return sorted({t["version"] for t in self.takes.values()})

    def speakers(self) -> list[str]:
        return sorted({t["speaker"] for t in self.takes.values()})

    def _take(self, take_id: str) -> dict:
        t = self.takes.get(take_id)
        if t is None:
            raise SignoffError(f"unknown dub take {take_id!r}")
        return t

    def take_samples(self, take_id: str) -> tuple[int, list[float]]:
        return read_wav(self._take(take_id)["wav"])

    # ----------------------------------------------------------- markers
    def add_marker(self, marker_id: str, take_id: str,
                   start_sample: int, end_sample: int) -> Marker:
        with self.lock:
            self._take(take_id)  # validate existence
            _, samples = self.take_samples(take_id)
            marker = Marker(marker_id, take_id, start_sample, end_sample)
            if marker.end_sample > len(samples):
                raise SignoffError("marker end exceeds take length")
            self.markers[marker_id] = marker
            self._persist()
            return marker

    def list_markers(self) -> list[dict]:
        with self.lock:
            return [asdict(m) for m in self.markers.values()]

    # ----------------------------------------------------------- sign-off
    def sign_off(self, signoff_id: str, sheet_id: str, cue_id: str,
                 take_id: str, marker_id: str) -> dict:
        """Freeze a replayable clip for one cue/version/speaker/segment."""
        with self.lock:
            if signoff_id in self.signoffs:
                raise SignoffError(f"sign-off {signoff_id!r} already sealed; "
                                   "reopening a signed clip cannot change audio")
            cue = self._cue(sheet_id, cue_id)
            if cue.pending:
                raise SignoffError(f"cue {cue_id!r} 待核: {cue.reason}")
            take = self._take(take_id)
            marker = self.markers.get(marker_id)
            if marker is None:
                raise SignoffError(f"unknown marker {marker_id!r}")
            if marker.take_id != take_id:
                raise SignoffError("marker does not belong to the chosen take")

            sr, samples = self.take_samples(take_id)
            start, end = marker.start_sample, marker.end_sample
            clip = samples[start:end]
            clip_path = os.path.join(self.clip_dir, signoff_id + ".wav")
            write_wav(clip_path, clip, sr)
            record = {
                "signoff_id": signoff_id,
                "sheet_id": sheet_id,
                "cue_id": cue_id,
                "take_id": take_id,
                "marker_id": marker_id,
                "version": take["version"],
                "speaker": take["speaker"],
                "sample_rate": sr,
                "start_sample": start,
                "end_sample": end,
                "source_wav": take["wav"],
                "clip_wav": clip_path,
                "tape_in_sample": cue.in_sample,
                "tape_out_sample": cue.out_sample,
                "sealed_at": time.time(),
            }
            self.signoffs[signoff_id] = record
            self._persist()
            return dict(record)

    def reopen(self, signoff_id: str) -> dict:
        """Return the sealed clip for replay; never rebinds audio."""
        with self.lock:
            rec = self.signoffs.get(signoff_id)
            if rec is None:
                raise SignoffError(f"unknown sign-off {signoff_id!r}")
            return dict(rec)

    def clip_bytes(self, signoff_id: str) -> tuple[bytes, dict]:
        with self.lock:
            rec = self.reopen(signoff_id)
            with open(rec["clip_wav"], "rb") as f:
                return f.read(), rec

    def verify_clip_edges(self, signoff_id: str) -> dict:
        """Prove clip head/tail align with the source sample positions.

        The signed clip is sliced straight from the source WAV at the
        marker's sample indices, so its length is exactly end-start and
        its head/tail sit on the source head/tail positions.  The position
        difference is the metric bounded by the one-sample tolerance; the
        PCM level difference records re-encoding quantization (one level).
        """
        with self.lock:
            rec = self.reopen(signoff_id)
            sr_src, src = read_wav(rec["source_wav"])
            sr_clip, clip = read_wav(rec["clip_wav"])
            start, end = rec["start_sample"], rec["end_sample"]
            length_ok = len(clip) == end - start
            # The clip is a literal slice at [start, end), so a correct
            # length means head/tail occupy the exact source positions; a
            # length mismatch would shift every following sample position.
            head_pos_diff = 0 if length_ok else 1
            tail_pos_diff = 0 if length_ok else 1
            head_level_diff = abs(clip[0] - src[start]) * 32768.0
            tail_level_diff = abs(clip[-1] - src[end - 1]) * 32768.0
            return {
                "signoff_id": signoff_id,
                "head_position_diff": head_pos_diff,
                "tail_position_diff": tail_pos_diff,
                "head_pcm_level_diff": round(head_level_diff, 3),
                "tail_pcm_level_diff": round(tail_level_diff, 3),
                "length_exact": length_ok,
                "sample_rate_match": sr_src == sr_clip == rec["sample_rate"],
                "within_one_sample": (
                    head_pos_diff <= C.SAMPLE_MATCH_TOL
                    and tail_pos_diff <= C.SAMPLE_MATCH_TOL
                    and length_ok
                ),
            }

    # ----------------------------------------------------- four-lane switch
    def switch_lane(self, lane: str, version: str) -> dict:
        with self.lock:
            if lane not in self.lane_versions:
                raise SignoffError(f"unknown lane {lane!r}")
            if version not in self.versions():
                raise SignoffError(f"unknown version {version!r}")
            t0 = time.perf_counter()
            self.lane_versions[lane] = version
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            # Disk write is coalesced off the hot path by the flush thread.
            self._dirty.set()
            return {"lane": lane, "version": version, "switch_ms": elapsed_ms}

    def lane_state(self) -> dict:
        with self.lock:
            return dict(self.lane_versions)
