"""Stdlib-only web sandbox: curve dashboard, checkpoint ops, listening UI.

Run:  python3 -m sandbox serve --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from . import config as C
from .checkpoint import read_checkpoint, write_checkpoint
from .corpus import Corpus, build_corpus
from .model import AdamState, MLP, predict
from .signoff import SignoffError, SignoffStore
from .trainer import DualLaneTrainer

STATIC_DIR = os.path.join(C.PACKAGE_DIR, "web_static")
SAFE_RID = re.compile(r"^[A-Za-z0-9_]+$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")
SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


class SandboxApp:
    def __init__(self) -> None:
        if not os.path.exists(os.path.join(C.DATA_DIR, "manifest.json")):
            build_corpus()
        self.corpus = Corpus.load()
        self.lock = threading.RLock()
        self.session = self._open_initial_session()
        self.job: dict = {"running": False, "total": 0, "done": 0, "points": [], "error": None}
        self.job_thread: threading.Thread | None = None
        self.signoff = SignoffStore()
        if not self.signoff.takes:
            self.signoff.seed_demo()

    def _open_initial_session(self) -> DualLaneTrainer:
        if os.path.isdir(C.CANONICAL_CHECKPOINT) and os.path.exists(
            os.path.join(C.CANONICAL_CHECKPOINT, "meta.json")
        ):
            return DualLaneTrainer.load(self.corpus, C.CANONICAL_CHECKPOINT, keep_snapshots=True)
        return DualLaneTrainer(self.corpus, keep_snapshots=True)

    # ------------------------------------------------------------ checkpoints
    def list_checkpoints(self) -> list[dict]:
        out = []
        if not os.path.isdir(C.CHECKPOINT_DIR):
            return out
        for name in sorted(os.listdir(C.CHECKPOINT_DIR)):
            d = os.path.join(C.CHECKPOINT_DIR, name)
            meta_path = os.path.join(d, "meta.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    out.append({
                        "name": name,
                        "path": d,
                        "step": meta.get("step"),
                        "processed": meta.get("total_processed"),
                        "assignment": meta.get("assignment"),
                        "mtime": int(os.path.getmtime(meta_path)),
                    })
                except (json.JSONDecodeError, OSError):
                    continue
        return out

    def resolve_checkpoint(self, name: str | None) -> str:
        if not name or name == "canonical":
            return C.CANONICAL_CHECKPOINT
        if not SAFE_NAME.match(name):
            raise ValueError("invalid checkpoint name")
        path = os.path.join(C.CHECKPOINT_DIR, name)
        if not os.path.isfile(os.path.join(path, "meta.json")):
            raise FileNotFoundError(name)
        return path

    def load_checkpoint(self, name: str | None) -> dict:
        path = self.resolve_checkpoint(name)
        with self.lock:
            self.session = DualLaneTrainer.load(self.corpus, path, keep_snapshots=True)
            return self.session.summary()

    def reset_fresh(self) -> dict:
        with self.lock:
            self.session = DualLaneTrainer(self.corpus, keep_snapshots=True)
            return self.session.summary()

    def swap(self) -> dict:
        with self.lock:
            self.session.swap_assignment()
            return self.session.summary()

    def save_current(self, name: str) -> dict:
        if not SAFE_NAME.match(name):
            raise ValueError("invalid checkpoint name")
        path = os.path.join(C.CHECKPOINT_DIR, name)
        with self.lock:
            self.session.save(path, extra={"role": "web-save-current"})
            return {"saved": path, "step": self.session.step}

    def save_at_step(self, step: int, name: str) -> dict:
        if not SAFE_NAME.match(name):
            raise ValueError("invalid checkpoint name")
        path = os.path.join(C.CHECKPOINT_DIR, name)
        with self.lock:
            if step == self.session.step:
                self.session.save(path, extra={"role": f"web-save-at-{step}"})
                return {"saved": path, "step": step}
            snap = self.session.snapshots.get(step)
            if snap is None:
                raise KeyError(f"no snapshot at update {step}")
            model = MLP(seed=C.SEED)
            model.set_flat_params(snap.params)
            opt = AdamState(m=list(snap.adam_m), v=list(snap.adam_v), t=snap.adam_t)
            point = snap.curve[-1] if snap.curve else {}
            meta = {
                "format": "pronunciation-sandbox-checkpoint/1",
                "step": snap.step,
                "seed": self.session.seed,
                "chunk_per_lane": self.session.chunk,
                "global_batch": 2 * self.session.chunk,
                "learning_rate": C.LEARNING_RATE,
                "adam_beta1": C.ADAM_BETA1,
                "adam_beta2": C.ADAM_BETA2,
                "adam_eps": C.ADAM_EPS,
                "grad_clip_norm": C.GRAD_CLIP_NORM,
                "cursors": point.get("cursors", {}),
                "assignment": point.get("assignment", self.session.assignment),
                "total_processed": point.get("processed", snap.step * 2 * self.session.chunk),
                "curve": snap.curve,
                "swap_events": [],
                "corpus_seed": self.corpus.manifest.get("seed"),
                "vowels": list(C.VOWELS),
                "role": f"web-save-at-{step}",
            }
            write_checkpoint(path, meta=meta, model=model, opt=opt)
            return {"saved": path, "step": step}

    # -------------------------------------------------------------- training
    def start_training(self, steps: int) -> dict:
        if self.job.get("running"):
            return {"started": False, "error": "training already running"}
        steps = max(1, min(int(steps), 20))
        self.job = {"running": True, "total": steps, "done": 0, "points": [], "error": None}
        self.job_thread = threading.Thread(target=self._train_worker, args=(steps,), daemon=True)
        self.job_thread.start()
        return {"started": True, "total": steps}

    def _train_worker(self, steps: int) -> None:
        try:
            with self.lock:
                def progress(p: dict) -> None:
                    self.job["done"] += 1
                    self.job["points"].append({
                        "step": p["step"],
                        "global_loss": p["global_loss"],
                        "global_accuracy": p["global_accuracy"],
                        "lane_loss": p["lane_loss"],
                        "lane_accuracy": p["lane_accuracy"],
                        "lane_split": p["lane_split"],
                    })
                self.session.run_updates(steps, progress=progress)
            self.job["running"] = False
        except Exception as exc:  # surface to UI
            self.job["running"] = False
            self.job["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    def predict_recording(self, rid: str) -> dict:
        if not SAFE_RID.match(rid) or rid not in self.corpus.by_id:
            raise KeyError(rid)
        with self.lock:
            x = self.corpus.normalized(rid)
            t0 = time.perf_counter()
            idx, probs = predict(self.session.model, x)
            ms = (time.perf_counter() - t0) * 1000.0
        rec = self.corpus.recording(rid)
        return {
            "rid": rid,
            "text": rec["text"],
            "target": rec["target"],
            "target_cn": C.VOWEL_CN[rec["target"]],
            "predicted": C.VOWELS[idx],
            "predicted_cn": C.VOWEL_CN[C.VOWELS[idx]],
            "confidence": probs[idx],
            "probabilities": [
                {"vowel": v, "cn": C.VOWEL_CN[v], "p": probs[i]}
                for i, v in enumerate(C.VOWELS)
            ],
            "latency_ms": round(ms, 2),
            "model_step": self.session.step,
            "param_count": self.session.model.param_count(),
        }

    def recordings(self, split: str) -> list[dict]:
        if split not in ("eval", "train_short", "train_long"):
            split = "eval"
        ids = self.corpus.split_ids(split)
        out = []
        for rid in ids:
            r = self.corpus.recording(rid)
            out.append({
                "id": rid,
                "text": r["text"],
                "target": r["target"],
                "target_cn": C.VOWEL_CN[r["target"]],
                "split": r["split"],
                "duration": round(r["duration"], 2),
                "url": f"/api/audio/{rid}.wav",
            })
        return out

    # ------------------------------------------------------------- sign-off
    @staticmethod
    def _require_id(value: str, label: str) -> str:
        if not isinstance(value, str) or not SAFE_ID.match(value):
            raise SignoffError(f"invalid {label}")
        return value

    def signoff_overview(self) -> dict:
        store = self.signoff
        return {
            "sheets": store.list_sheets(),
            "pending": store.pending_cues(),
            "versions": store.versions(),
            "speakers": store.speakers(),
            "lanes": store.lane_state(),
            "signoff_count": len(store.signoffs),
            "target": C.SIGNOFF_TARGET,
            "switch_limit_ms": C.SIGNOFF_SWITCH_LIMIT_MS,
        }

    def signoff_takes(self, version: str | None) -> dict:
        if version is not None and version and not SAFE_ID.match(version):
            raise SignoffError("invalid version")
        return {"takes": self.signoff.list_takes(version or None)}

    def signoff_cues(self, sheet_id: str | None, pending_only: bool) -> dict:
        if sheet_id and not SAFE_ID.match(sheet_id):
            raise SignoffError("invalid sheet id")
        return {"cues": self.signoff.list_cues(sheet_id or None,
                                                pending_only=pending_only)}

    def signoff_import(self, payload: dict) -> dict:
        return {"imported": self.signoff.import_sheet(payload)}

    def signoff_add_marker(self, data: dict) -> dict:
        marker = self.signoff.add_marker(
            self._require_id(str(data["marker_id"]), "marker_id"),
            self._require_id(str(data["take_id"]), "take_id"),
            int(data["start_sample"]), int(data["end_sample"]),
        )
        from dataclasses import asdict
        return {"marker": asdict(marker)}

    def signoff_sign(self, data: dict) -> dict:
        rec = self.signoff.sign_off(
            self._require_id(str(data["signoff_id"]), "signoff_id"),
            self._require_id(str(data["sheet_id"]), "sheet_id"),
            self._require_id(str(data["cue_id"]), "cue_id"),
            self._require_id(str(data["take_id"]), "take_id"),
            self._require_id(str(data["marker_id"]), "marker_id"),
        )
        return {"signoff": rec, "edge_check": self.signoff.verify_clip_edges(rec["signoff_id"])}

    def signoff_reopen(self, signoff_id: str) -> dict:
        signoff_id = self._require_id(signoff_id, "signoff_id")
        return {"signoff": self.signoff.reopen(signoff_id),
                "edge_check": self.signoff.verify_clip_edges(signoff_id),
                "clip_url": f"/api/signoff/clip/{signoff_id}.wav"}

    def signoff_list(self) -> dict:
        return {"signoffs": list(self.signoff.signoffs.values())}

    def signoff_switch_lane(self, data: dict) -> dict:
        return {"lane": self.signoff.switch_lane(
            self._require_id(str(data["lane"]), "lane"),
            self._require_id(str(data["version"]), "version"))}


def make_handler(app: SandboxApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "SandboxHTTP/1.0"

        def log_message(self, fmt: str, *args) -> None:  # quiet unless error
            pass

        # ------------------------------------------------------------- helpers
        def _json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _bytes(self, data: bytes, ctype: str, status: int = 200, cache: str = "no-cache") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                return {}

        def _static(self, rel: str, ctype: str) -> None:
            path = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if not path.startswith(STATIC_DIR + os.sep) or not os.path.isfile(path):
                self._json({"error": "not found"}, 404)
                return
            with open(path, "rb") as f:
                self._bytes(f.read(), ctype, cache="no-cache")

        # ------------------------------------------------------------- GET
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(parsed.path)
            query = urllib.parse.parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    self._static("index.html", "text/html; charset=utf-8")
                elif path == "/static/app.js":
                    self._static("app.js", "application/javascript; charset=utf-8")
                elif path == "/static/style.css":
                    self._static("style.css", "text/css; charset=utf-8")
                elif path == "/api/health":
                    self._json({"ok": True, "param_count": C.MODEL_PARAMS,
                                "checkpoint": os.path.isdir(C.CANONICAL_CHECKPOINT)})
                elif path == "/api/state":
                    with app.lock:
                        self._json({"session": app.session.summary(),
                                    "checkpoints": app.list_checkpoints(),
                                    "job": app.job})
                elif path == "/api/checkpoints":
                    self._json({"checkpoints": app.list_checkpoints()})
                elif path == "/api/recordings":
                    split = query.get("split", ["eval"])[0]
                    self._json({"recordings": app.recordings(split)})
                elif path.startswith("/api/audio/"):
                    rid = os.path.basename(path[len("/api/audio/"):])
                    if rid.endswith(".wav"):
                        rid = rid[:-4]
                    if not SAFE_RID.match(rid) or rid not in app.corpus.by_id:
                        self._json({"error": "unknown recording"}, 404)
                        return
                    wav_path = app.corpus.wav_path(rid)
                    with open(wav_path, "rb") as f:
                        self._bytes(f.read(), "audio/wav", cache="public, max-age=3600")
                elif path == "/api/report":
                    rp = os.path.join(C.CHECKPOINT_DIR, "acceptance_report.json")
                    if os.path.isfile(rp):
                        with open(rp, "rb") as f:
                            self._bytes(f.read(), "application/json; charset=utf-8")
                    else:
                        self._json({"error": "no report yet"}, 404)
                elif path == "/api/signoff/overview":
                    self._json(app.signoff_overview())
                elif path == "/api/signoff/takes":
                    version = query.get("version", [None])[0]
                    self._json(app.signoff_takes(version))
                elif path == "/api/signoff/cues":
                    sheet_id = query.get("sheet", [None])[0]
                    pending_only = query.get("pending", ["0"])[0] in ("1", "true", "yes")
                    self._json(app.signoff_cues(sheet_id, pending_only))
                elif path == "/api/signoff/list":
                    self._json(app.signoff_list())
                elif path.startswith("/api/signoff/clip/"):
                    signoff_id = os.path.basename(path[len("/api/signoff/clip/"):])
                    if signoff_id.endswith(".wav"):
                        signoff_id = signoff_id[:-4]
                    data, _rec = app.signoff.clip_bytes(signoff_id)
                    self._bytes(data, "audio/wav", cache="no-store")
                else:
                    self._json({"error": "not found", "path": path}, 404)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        # ------------------------------------------------------------- POST
        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(parsed.path)
            data = self._read_json()
            try:
                if path == "/api/predict":
                    rid = data.get("rid", "")
                    self._json(app.predict_recording(rid))
                elif path == "/api/swap":
                    self._json({"session": app.swap()})
                elif path == "/api/train":
                    self._json(app.start_training(int(data.get("steps", C.RESUME_STEPS))))
                elif path == "/api/job":
                    self._json(app.job)
                elif path == "/api/load-checkpoint":
                    self._json({"session": app.load_checkpoint(data.get("name"))})
                elif path == "/api/reset-fresh":
                    self._json({"session": app.reset_fresh()})
                elif path == "/api/save-current":
                    name = data.get("name", f"step_{app.session.step}")
                    self._json(app.save_current(name))
                elif path == "/api/save-at":
                    self._json(app.save_at_step(int(data["step"]), data.get("name", f"curve_step_{data['step']}")))
                elif path == "/api/signoff/import-sheet":
                    self._json(app.signoff_import(data))
                elif path == "/api/signoff/marker":
                    self._json(app.signoff_add_marker(data))
                elif path == "/api/signoff/sign":
                    self._json(app.signoff_sign(data))
                elif path == "/api/signoff/reopen":
                    self._json(app.signoff_reopen(str(data.get("signoff_id", ""))))
                elif path == "/api/signoff/switch-lane":
                    self._json(app.signoff_switch_lane(data))
                else:
                    self._json({"error": "not found", "path": path}, 404)
            except KeyError as exc:
                self._json({"error": f"unknown resource: {exc}"}, 404)
            except (ValueError, FileNotFoundError) as exc:
                self._json({"error": str(exc)}, 400)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    app = SandboxApp()
    handler = make_handler(app)
    httpd = ThreadingHTTPServer((host, port), handler)
    print(f"发音训练沙盘已启动: http://{host}:{port}")
    print(f"模型参数: {C.MODEL_PARAMS}  存点: {C.CANONICAL_CHECKPOINT}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        httpd.server_close()
