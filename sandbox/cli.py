"""Command line interface for the pronunciation training sandbox."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import config as C
from .corpus import Corpus, build_corpus
from .protocol import format_report, run_acceptance
from .checkpoint import read_checkpoint, restore_model
from .model import predict


def cmd_build_data(args: argparse.Namespace) -> int:
    manifest = build_corpus(force=args.force)
    print(f"corpus ready: {len(manifest['recordings'])} recordings at {C.DATA_DIR}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    corpus = Corpus.load() if os.path.exists(os.path.join(C.DATA_DIR, "manifest.json")) else build_corpus()
    from .trainer import DualLaneTrainer
    trainer = DualLaneTrainer(corpus)
    print(f"training fresh from step 0, saving at update {C.SAVE_AT_UPDATE} ...")
    for p in trainer.run_updates(C.SAVE_AT_UPDATE, progress=lambda p: print(
        f"  update {p['step']:>2}: global_loss={p['global_loss']:.4f} "
        f"acc={p['global_accuracy']:.2f} processed={p['processed']}")):
        pass
    trainer.save(C.CANONICAL_CHECKPOINT, extra={"role": "canonical-save-at-7"})
    print(f"checkpoint saved: {C.CANONICAL_CHECKPOINT}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = run_acceptance(dual_core=args.dual_core, rebuild_canonical=not args.no_rebuild)
    print(format_report(report))
    return 0 if report["passed"] else 1


def cmd_predict(args: argparse.Namespace) -> int:
    corpus = Corpus.load()
    ckpt = args.checkpoint or C.CANONICAL_CHECKPOINT
    rid = args.recording
    if rid is None:
        rid = corpus.split_ids("eval")[0]
    t0 = time.perf_counter()
    cp = read_checkpoint(ckpt)
    model = restore_model(cp)
    t_load = time.perf_counter() - t0
    x = corpus.normalized(rid)
    t1 = time.perf_counter()
    idx, probs = predict(model, x)
    t_pred = time.perf_counter() - t1
    rec = corpus.recording(rid)
    out = {
        "recording": rid,
        "text": rec["text"],
        "true_vowel": rec["target"],
        "true_vowel_cn": C.VOWEL_CN[rec["target"]],
        "checkpoint_step": cp.meta["step"],
        "predicted_vowel": C.VOWELS[idx],
        "predicted_vowel_cn": C.VOWEL_CN[C.VOWELS[idx]],
        "confidence": probs[idx],
        "probabilities": {v: round(probs[i], 6) for i, v in enumerate(C.VOWELS)},
        "load_s": round(t_load, 4),
        "predict_s": round(t_pred, 4),
        "total_s": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .web import serve
    serve(host=args.host, port=args.port)
    return 0


def cmd_signoff_verify(args: argparse.Namespace) -> int:
    from .signoff_protocol import format_signoff_report, run_signoff_acceptance
    report = run_signoff_acceptance(base_dir=args.dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_signoff_report(report))
    return 0 if report["passed"] else 1


def cmd_signoff_seed(args: argparse.Namespace) -> int:
    from .signoff import SignoffStore
    store = SignoffStore(base_dir=args.dir or C.SIGNOFF_DIR)
    summary = store.seed_demo(force=args.force)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sandbox", description="发音训练沙盘")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-data", help="generate the long/short sentence corpus")
    p_build.add_argument("--force", action="store_true")
    p_build.set_defaults(func=cmd_build_data)

    p_prep = sub.add_parser("prepare", help="train from scratch and save the step-7 checkpoint")
    p_prep.set_defaults(func=cmd_prepare)

    p_ver = sub.add_parser("verify", help="run the full pause/resume/swap acceptance")
    p_ver.add_argument("--dual-core", action="store_true")
    p_ver.add_argument("--no-rebuild", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    p_pred = sub.add_parser("predict", help="run one vowel prediction from a checkpoint")
    p_pred.add_argument("--recording", default=None)
    p_pred.add_argument("--checkpoint", default=None)
    p_pred.set_defaults(func=cmd_predict)

    p_serve = sub.add_parser("serve", help="start the web sandbox UI + API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    p_so_seed = sub.add_parser("signoff-seed", help="import demo tape sheets and dub takes")
    p_so_seed.add_argument("--dir", default=None, help="sign-off data directory")
    p_so_seed.add_argument("--force", action="store_true")
    p_so_seed.set_defaults(func=cmd_signoff_seed)

    p_so = sub.add_parser("signoff-verify", help="run the cross-version sign-off acceptance")
    p_so.add_argument("--dir", default=None, help="sign-off data directory")
    p_so.add_argument("--json", action="store_true", help="print the raw JSON report")
    p_so.set_defaults(func=cmd_signoff_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
