"""mm2npz.py <name.tar.gz> <name> <out.npz> — one SuiteSparse Matrix Market archive -> scipy .npz. Run with python3 -I.

The archive is untrusted data: nothing is extracted by path. The one member <name>/<name>.mtx (a regular file) is read
through tarfile.extractfile into <dir of out>/<name>.mtx, parsed with scipy.io.mmread only, and saved as CSR.
"""
import os
import sys
import tarfile

import scipy.io
import scipy.sparse as sp

tgz, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
want = f"{name}/{name}.mtx"
mtx = os.path.join(os.path.dirname(os.path.abspath(out)), name + ".mtx")
with tarfile.open(tgz, "r:gz") as tf:
    m = next((x for x in tf if x.name == want and x.isreg()), None)
    assert m is not None, f"{tgz}: no regular member {want}"
    assert m.size < 4 << 30, m.size
    src = tf.extractfile(m)
    with open(mtx, "wb") as f:
        while True:
            blk = src.read(1 << 24)
            if not blk:
                break
            f.write(blk)
A = sp.csr_matrix(scipy.io.mmread(mtx))
A.sum_duplicates()
A.sort_indices()
sp.save_npz(out, A)
print(f"{name}: {A.shape[0]:,} x {A.shape[1]:,}, nnz {A.nnz:,}, dtype {A.dtype} -> {out}")
