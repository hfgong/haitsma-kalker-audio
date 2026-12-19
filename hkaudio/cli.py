# SPDX-License-Identifier: MIT
# Copyright (c) 2026 hfgong
"""Command line: hkaudio compare A B | hkaudio group FILE... | hkaudio fingerprint FILE"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from .fingerprint import bit_error_rate, fingerprint_file, group_by_audio


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hkaudio", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fingerprint", help="print a file's fingerprint as hex")
    p.add_argument("file")

    p = sub.add_parser("compare", help="bit error rate between two files (0 = identical, ~0.5 = unrelated)")
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--max-offset", type=float, default=2.0, help="seconds of misalignment to search (default 2)")

    p = sub.add_parser("group", help="group files whose audio is the same")
    p.add_argument("files", nargs="+")
    p.add_argument("--threshold", type=float, default=0.15, help="max BER to count as the same audio (default 0.15)")
    p.add_argument("--max-offset", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=8)

    a = ap.parse_args(argv)
    if a.cmd == "fingerprint":
        fp = fingerprint_file(a.file)
        if fp is None:
            print("no audible audio", file=sys.stderr); return 1
        print(fp.hex()); return 0

    if a.cmd == "compare":
        fa, fb = fingerprint_file(a.a), fingerprint_file(a.b)
        if fa is None or fb is None:
            print("one of the files has no audible audio", file=sys.stderr); return 1
        print(f"{bit_error_rate(fa, fb, max_offset_s=a.max_offset):.4f}"); return 0

    with ThreadPoolExecutor(a.jobs) as ex:  # ffmpeg decoding dominates and runs in subprocesses
        fps = list(ex.map(fingerprint_file, a.files))
    for n, g in enumerate(group_by_audio(fps, a.threshold, max_offset_s=a.max_offset), 1):
        for i in g:
            print(f"{n}\t{a.files[i]}" + ("\t(no audio)" if fps[i] is None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
