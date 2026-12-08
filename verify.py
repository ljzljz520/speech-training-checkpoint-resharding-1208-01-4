#!/usr/bin/env python3
"""Acceptance entry point for the pronunciation training sandbox.

Runs the full pause/save/resume/swap protocol and exits non-zero if any
guarantee is violated.

Usage:
    python3 verify.py                 # full acceptance
    python3 verify.py --dual-core     # pin to two CPUs for the timing check
    python3 verify.py --no-rebuild    # reuse the existing canonical checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sandbox.protocol import format_report, run_acceptance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Pronunciation sandbox acceptance")
    parser.add_argument("--dual-core", action="store_true",
                        help="restrict the process to two CPUs for the timing check")
    parser.add_argument("--no-rebuild", action="store_true",
                        help="do not regenerate the canonical step-7 checkpoint")
    parser.add_argument("--json", action="store_true", help="print the raw JSON report")
    args = parser.parse_args()

    report = run_acceptance(
        dual_core=args.dual_core,
        rebuild_canonical=not args.no_rebuild,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
