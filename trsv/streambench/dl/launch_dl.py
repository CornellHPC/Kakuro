#!/usr/bin/env python3
"""launch_dl.py <carrier artifact .tar.gz> [dl_run.py args...] — run dl_run.py on the CS-3 through SdkLauncher.

dl_run.py compiles its own layout on the worker (SdkLayout.compile needs the system's I/O locations, which only the
platform object of the real system has), so the artifact given to SdkLauncher is only a carrier: any packaged
hardware build (e.g. a streambench cs_*.tar.gz). Run it under trsv/launch_wd.sh with WD_RUN set.
"""
import os
import shlex
import sys

from cerebras.sdk.client import SdkLauncher

carrier = sys.argv[1]
extra = " ".join(shlex.quote(a) for a in sys.argv[2:])
here = os.path.dirname(os.path.abspath(__file__))
with SdkLauncher(carrier, simulator=False, disable_version_check=True) as launcher:
    launcher.stage(os.path.join(here, "dl_run.py"))
    launcher.stage(os.path.join(here, "dl_cell.csl"))
    # what the worker has (the layout is compiled there)
    print(launcher.run("echo worker: $(hostname) $(nproc) cpus; which cslc cslc-driver cs_python 2>&1; ls"), flush=True)
    cmd = f"cs_python dl_run.py --cmaddr %CMADDR% {extra} 2>&1; echo dl_run exit=$?"
    print("run:", cmd, flush=True)
    print(launcher.run(cmd), flush=True)
