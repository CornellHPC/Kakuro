#!/usr/bin/env python3
"""mikado_pca_check.py -- float64 accuracy of Mikado's own PCA (grapp PCs via evaluate.py -a pca -b cusparse).

Mikado's PCA solves the standardized X X^T of DIPLOID INDIVIDUALS (haploid=False; n_ind = n / 2). With A (n_ind x n)
summing each individual's two haplotypes, X - 2 p 1^T = A P G and so  X_std X_std^T = A (P G D G^T P) A^T, the
haplotype operator of the Lanczos runs (gpu_lanczos.py) folded onto individuals. This script
  1. builds Mikado's own operator exactly as PCs does (GRGSpMVCalculator, _allele_frequencies(adjust_missing=True),
     get_operator("XXT", standardized=True)(..., haploid=False)) and compares it on a random vector with
     A Kc A^T computed from gpu_lanczos.MikadoOp (float64, standardized weights), haplotypes 2i, 2i+1 -> individual i
  2. computes a float64 reference of the top-k eigenpairs of Mikado's operator (the wafer's Lanczos, float64, to
     --ref-tol, cap 190), on Mikado's operator itself
  3. for each Mikado run (TSV of eigenvectors, full precision): lambda = the vector's Rayleigh quotient in float64
     (the record prints eig_vals to 9 digits), relative residual ||M u - lambda u|| / (|lambda| ||u||) with Mikado's
     float64 operator, eigenvalue error and |cosine| against the reference, record eig_vals vs the quotients
"""
import argparse
import json
import os
import sys
import time
from contextlib import ExitStack

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_lanczos import MikadoOp, std_weights, lanczos, ritz  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="label=tsv_path:record_jsonl (last record line used)")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--ref-tol", type=float, default=1e-10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cupy as cp
    import pandas as pd
    from pygrgl_spmv import make_backend_cusparse, make_runconfig_pca, load_grg_spmv_multi
    from grapp.grg_calculator import GRGSpMVCalculator
    import grapp.linalg as gl

    rec = dict(tag=a.tag, job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)
    with ExitStack() as stack:
        g = GRGSpMVCalculator(load_grg_spmv_multi([a.grg_spmv], make_backend_cusparse(device=0, capture=True,
                              native=True), make_runconfig_pca(force_spmm=False), stack)[0])
        freqs = gl._allele_frequencies(g, adjust_missing=True)
        M = g.get_operator("XXT", standardized=True)(g, freqs, haploid=False, mutation_filter=None)
        nind = int(g.num_individuals)
        op64 = MikadoOp(a.grg_spmv, np.float64, stack)
        D, winfo = std_weights(op64)
        op64.set_weights(D)
        n = op64.n
        rec.update(n_hap=n, n_ind=nind, weights=winfo)

        def Mx(u):
            return cp.asarray(M.matvec(u)).ravel()

        def ours(u):                                   # A Kc A^T u, haplotypes 2i, 2i+1 -> individual i
            x = cp.repeat(u, 2)
            x = x - x.mean()
            y = op64(x)
            y = y - y.mean()
            return y.reshape(nind, 2).sum(axis=1)

        u = cp.asarray(np.random.default_rng(7).standard_normal(nind))
        m1, o1 = Mx(u), ours(u)
        scale = float(cp.vdot(o1, m1) / cp.vdot(o1, o1))
        rec["operator_check"] = dict(rel_diff=float(cp.linalg.norm(m1 - o1) / cp.linalg.norm(m1)),
                                     rel_diff_after_scale=float(cp.linalg.norm(m1 - scale * o1) / cp.linalg.norm(m1)),
                                     scale=scale)
        print("OPCHECK", json.dumps(rec["operator_check"]), flush=True)

        t0 = time.perf_counter()
        start = np.random.default_rng(2024).standard_normal(nind).astype(np.float32)
        rr = lanczos(cp, Mx, nind, a.k, 190, a.ref_tol, 8, np.float64, start,
                     sync=lambda: cp.cuda.Device(0).synchronize())
        th, V, est = ritz(cp, rr, a.k, np.float64)
        rec["reference"] = dict(steps=rr["steps"], est_max=float(est.max()), theta=th.tolist(),
                                seconds=time.perf_counter() - t0)
        print(f"REF steps={rr['steps']} est_max={est.max():.2e} theta0={th[0]:.6e}", flush=True)
        Vr = cp.asnumpy(V)
        del rr

        rec["runs"] = {}
        for spec in a.runs:
            label, rest = spec.split("=", 1)
            tsv, rj = rest.split(":", 1)
            lines = [ln for ln in open(rj) if ln.strip()]
            r = json.loads(lines[-1])
            ev = r["output_summary"]["eig_vals"]
            if isinstance(ev, str):                    # _record.py stores the numpy repr as a string
                ev = ev.replace("[", " ").replace("]", " ").split()
            lam = np.array([float(x) for x in ev], dtype=np.float64)
            U = pd.read_csv(tsv, sep="\t", index_col=0).to_numpy(dtype=np.float64).T     # (k, n_ind)
            # the record prints eig_vals with 9 significant digits, so the residual and the eigenvalue error use
            # each vector's own Rayleigh quotient (float64); the record's value is compared with it separately
            res, rq = [], []
            for i in range(U.shape[0]):
                ui = cp.asarray(U[i])
                mu = Mx(ui)
                q = float(cp.vdot(ui, mu) / cp.vdot(ui, ui))
                rq.append(q)
                res.append(float(cp.linalg.norm(mu - q * ui) / (abs(q) * cp.linalg.norm(ui))))
            rq = np.array(rq)
            kk = min(len(rq), len(th))
            lrel = np.abs(rq[:kk] - th[:kk]) / np.abs(th[:kk])
            rec_vs_rq = float(np.max(np.abs(lam[:kk] - rq[:kk]) / np.abs(rq[:kk])))
            cos = np.abs(np.einsum("ij,ij->i", U[:kk], Vr[:kk])) / (np.linalg.norm(U[:kk], axis=1) *
                                                                    np.linalg.norm(Vr[:kk], axis=1))
            out = dict(metrics=r.get("metrics"), effective_tol=r["output_summary"].get("effective_tol"),
                       params={k: r["params"].get(k) for k in ("pcs", "tol", "capture", "native", "force_spmm",
                                                                "seed", "tol_record")},
                       max_resid=max(res), resid=res, max_lam_rel=float(lrel.max()), min_cos=float(cos.min()),
                       record_lambda_vs_rq=rec_vs_rq, lam_rq=rq.tolist(),
                       n_cos_0999=int((cos > 0.999).sum()), n_resid_1e6=int(sum(x <= 1e-6 for x in res)))
            rec["runs"][label] = out
            print("RUNCHECK", label, json.dumps({k: v for k, v in out.items() if k != "resid"}, default=str),
                  flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print("WROTE", os.path.join(a.out, f"{a.tag}.json"))


if __name__ == "__main__":
    main()
