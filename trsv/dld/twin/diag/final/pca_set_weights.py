#!/usr/bin/env python3
"""pca_set_weights.py <artifact_path.json> <none | weights.npy>: the operator weights D a --mirror build runs with.
A stored-once build takes D as a table at run time (kernel m_val; the plan and the ELFs do not depend on its values),
so one build serves several weightings: the driver re-plans from artifact_path.json's matrix.fused_scale.
none = D = I (run_pca.py loads a table of ones when the build has MVAL = 1)."""
import json
import os
import sys

p, w = sys.argv[1], sys.argv[2]
c = json.load(open(p))
assert c.get("plan", {}).get("mirror"), "a --mirror build (D is the run-time table m_val)"
old = c["matrix"].get("fused_scale")
if w.lower() == "none":
    c["matrix"]["fused_scale"] = None
else:
    assert os.path.exists(w), w
    c["matrix"]["fused_scale"] = os.path.abspath(w)
json.dump(c, open(p, "w"))
print(f"{p}: fused_scale {old} -> {c['matrix']['fused_scale']}")
