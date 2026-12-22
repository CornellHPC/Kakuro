#!/usr/bin/env python3
"""suff_plan.py <compile_dld.py options> — the host half of compile_dld.py without cslc: plan, compile-time
parameters and artifact_path.json in the current directory, which is all dump_tables.py (and so the twin) needs of
a build. The compile step is replaced by a stub; nothing here can be launched."""
import os
import sys

_DLD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _DLD)
sys.path.insert(0, os.path.dirname(_DLD))
os.environ.setdefault("CSLC", "none")
import compile_dld  # noqa: E402

compile_dld.compile_local = lambda *a, **k: "none (host only, suff_plan.py)"
compile_dld.compile_csl = compile_dld.compile_local
sys.argv = ["compile_dld.py"] + sys.argv[1:] + ["--local-hw"]
compile_dld.main()
