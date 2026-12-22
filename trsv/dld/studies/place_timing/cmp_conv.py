#!/usr/bin/env python3
"""cmp_conv.py <new prefix> <reference prefix>: are the freshly converted files the same arrays as the inputs the
placement timing used? (npz bytes differ by zip timestamps, so compare contents.)"""
import sys

import numpy as np
import scipy.sparse as sp

new, ref = sys.argv[1], sys.argv[2]
ok = True
a, b = sp.load_npz(new + "_A.npz").tocsr(), sp.load_npz(ref + "_A.npz").tocsr()
same = a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices) \
    and np.array_equal(a.data, b.data)
print(f"A: shape {a.shape} nnz {a.nnz:,} same {same}")
ok &= same
for suf in ("_meta.npz", "_rhs.npz"):
    try:
        x, y = np.load(new + suf), np.load(ref + suf)
    except FileNotFoundError as e:
        print(f"{suf}: missing ({e.filename})")
        continue
    for k in sorted(set(x.files) | set(y.files)):
        if k not in x.files or k not in y.files:
            print(f"{suf} {k}: only in {'new' if k in x.files else 'ref'}")
            ok = False
            continue
        s = np.array_equal(x[k], y[k])
        print(f"{suf} {k}: {x[k].shape} same {s}")
        ok &= s
print("CONVERSION SAME AS INPUTS" if ok else "CONVERSION DIFFERS")
