#!/usr/bin/env python3
"""input_digests.py: the exact input vectors of every finished CS-3 run, recomputed on the host.

Every input vector a solve / operator / PCA driver sends to the wafer is made on the host, before the launch, from
a seed, the build's system (K, the b rows) and the run's command line; none depends on a chip output (the draw counts
are fixed: no draw depends on a convergence test or a check). This tool rebuilds them without a plan (the matrix
file's row pointers, the outputs list, the build's artifact_path.json) and writes one row per run and input role:
sha256 of the float32 bytes the driver packs, in its packing order (x_rows: ascending solver rows that carry b; PCA /
operator: the samples in x_rows order). Recomputed, not printed by the runs; the checks column says what agreed with
the run's own log (K, number of b rows, seed, valued, samples, printed LANCZOS_START hashes).

Run with the SDK's python (numpy 1.25.0, the generator the drivers used):
  $CS_PYTHON input_digests.py scan   --logs $LOGS --since 20261213 --roots $WORK/final --out runs.jsonl
  $CS_PYTHON input_digests.py digest --runs runs.jsonl --tree <tree>/trsv/dld --out input_digests.tsv
  $CS_PYTHON input_digests.py expect --build <dir> --driver run_pca.py --cmd "<args>" [--n N]   (vs draw_log.py)
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

import numpy as np

f32 = np.float32
FACT = [1.0, 2.0, 0.0, 0.5, 4.0]          # run_dld_test.py / run_mirror.py: the scaled copies of b~ (exact in f32)
LOG_RE = re.compile(r"^(offq_dld|pca_dld)_S(\d+)_(.+)_(\d{8})_(\d{6})\.log$")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


_FOUND = {}
_WSHA = {}


def find_input(name, bdir, art, roots=("$WORK/final/cmp/qin", "$WORK")):
    """A file the launcher staged by name (--rhs / --up-queries / --down-queries): the build dir, the matrix file's
    folder and its parent, then a search under `roots` (first hit; cached)."""
    if os.path.isabs(name) and os.path.exists(name):
        return name
    mdir = os.path.dirname((art.get("matrix") or {}).get("file") or bdir)
    for d in (bdir, mdir, os.path.dirname(mdir)) + tuple(os.path.expandvars(r) for r in roots[:1]):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    if name not in _FOUND:
        out = subprocess.run(["find", os.path.expandvars(roots[-1]), "-maxdepth", "6", "-name", os.path.basename(name)],
                             capture_output=True, text=True).stdout.split()
        _FOUND[name] = out[0] if out else None
    return _FOUND[name]


def sha_many(vs):
    h = hashlib.sha256()
    for v in vs:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ scan: logs -> run records
def parse_log(path):
    name = os.path.basename(path)
    m = LOG_RE.match(name)
    if not m:
        return None
    txt = open(path, errors="replace").read()
    if "Launching on CS-3 hardware" not in txt:
        return None
    a = re.search(r"^artifact_path: \./(cs_[0-9a-f]+\.tar\.gz)", txt, re.M)
    c = re.search(r"^run command:\s+cs_python (\S+) (.*)$", txt, re.M)
    if not (a and c):
        return None
    rec = dict(log=name, tag=m.group(3), date=f"{m.group(4)}_{m.group(5)}", artifact=a.group(1),
               driver=c.group(1), cmd=c.group(2).strip(), finished=bool(re.search(r"^RESULT", txt, re.M)))
    r = re.search(r"^  rhs: (.*)$", txt, re.M)
    rec["rhs_line"] = r.group(1) if r else None
    s = re.search(r"^  system: .*?\bK=([\d,]+)", txt, re.M)
    rec["K_log"] = int(s.group(1).replace(",", "")) if s else None
    n = re.search(r"^  (?:mirror \(graph stored once\)|same homes): ([\d,]+) samples", txt, re.M)
    rec["n_log"] = int(n.group(1).replace(",", "")) if n else None
    rec["lanczos_start"] = re.findall(r"^LANCZOS_START,run=([^,]+),seed=(\d+),sha256=([0-9a-f]+)", txt, re.M)
    return rec


def build_index(roots):
    idx = {}
    for root in roots:
        out = subprocess.run(["find", root, "-maxdepth", "7", "-name", "artifact_path.json"], capture_output=True,
                             text=True).stdout.split()
        for f in out:
            try:
                art = json.load(open(f))
            except (OSError, ValueError):
                continue
            key = os.path.basename(str(art.get("artifact_path", "")))
            if key:
                idx.setdefault(key, []).append(os.path.dirname(f))
    return idx


def cmd_scan(a):
    idx = build_index(a.roots)
    n_all = n_fin = 0
    with open(a.out, "w") as fo:
        for name in sorted(os.listdir(a.logs)):
            m = LOG_RE.match(name)
            if not m or m.group(4) < a.since:
                continue
            rec = parse_log(os.path.join(a.logs, name))
            if rec is None:
                continue
            n_all += 1
            if not rec["finished"]:
                continue
            n_fin += 1
            rec["builds"] = sorted(idx.get(rec["artifact"], []))
            fo.write(json.dumps(rec) + "\n")
    print(f"scan: {n_all} hardware logs since {a.since}, {n_fin} finished -> {a.out}")


# ------------------------------------------------------------------ the systems (light: no plan, no values)
def load_indptr(path):
    z = np.load(path)
    fmt = z["format"].item()
    fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
    assert fmt == "csr", f"{path}: format {fmt} (only csr)"
    return z["indptr"]


def file_info(path):
    st = os.stat(path)
    return dict(path=path, mtime=time.strftime("%Y%m%d_%H%M%S", time.gmtime(st.st_mtime)), size=st.st_size)


class System:
    """K, the b-row mask the plan uses (src_rows), d and the files read; as dld_matrix.build_system + plan_dld."""

    def __init__(self, art, tree=None):
        m, p = art["matrix"], art.get("plan", {})
        self.files, self.valued_known, self.d = [], None, None
        assert not m.get("contract"), "contracted systems: not handled"
        if m.get("general"):
            kind, *rest = str(m["general"]).split(":")
            assert kind == "lap2d", m["general"]
            sys.path.insert(0, tree)
            import dld_matrix as dm
            L = dm._lap2d_factor(int(rest[0]), int(rest[1]) if len(rest) > 1 else 0)
            self.K, self.d, self.valued_known = L.shape[0], L.diagonal().astype(np.float64), True
            self.kind, b_rows, empty = f"general {m['general']}", None, None
        else:
            if m.get("file") and m.get("cutoffs"):
                indptr = load_indptr(m["file"])
                self.files.append(file_info(m["file"]))
            else:                                    # a synthetic preset (the simulator check): the tree's builder
                for p_ in (tree, os.path.dirname(tree)):
                    if p_ not in sys.path:
                        sys.path.insert(0, p_)
                import dld_matrix as dm
                indptr = dm._grg_structure(m)[0].indptr
            Kf = len(indptr) - 1
            empty = np.diff(indptr) == 0
            nnz = int(indptr[-1])
            del indptr
            if m.get("val_seed") is not None:        # dld_matrix: N = D^-1 W, W then D drawn from one generator
                rng = np.random.default_rng(int(m["val_seed"]))
                for meth, cnt in (("uniform", nnz), ("random", nnz)):
                    for o in range(0, cnt, 1 << 24):
                        k_ = min(1 << 24, cnt - o)
                        rng.uniform(m.get("val_lo", 0.5), m.get("val_hi", 1.5), k_) if meth == "uniform" else rng.random(k_)
                self.d = rng.uniform(m.get("diag_lo", 1.0), m.get("diag_hi", 2.0), Kf) * \
                    np.where(rng.random(Kf) < 0.5, -1.0, 1.0)
                self.valued_known = True
            y_up = None
            if m.get("outputs"):
                rows = np.load(m["outputs"]).astype(np.int64)
                self.files.append(file_info(m["outputs"]))
                rows = rows[rows >= 0]
                y_up = np.zeros(Kf, dtype=bool)
                y_up[rows] = True
            if m.get("down"):
                self.K, self.kind = Kf, "DOWN"
                b_rows = np.ones(Kf, dtype=bool) if y_up is None else y_up[::-1].copy()
            elif m.get("fused"):
                self.K, self.kind = 2 * Kf, "fused"
                b_rows = np.concatenate([empty, np.zeros(Kf, dtype=bool)])
            else:
                self.K, self.kind, b_rows = Kf, "UP", None
        if b_rows is not None:
            self.src = np.flatnonzero(b_rows)
        elif p.get("b_sources"):
            self.src = np.flatnonzero(empty) if empty is not None else None
        else:
            self.src = None
        self.empty_rows = None if empty is None else np.flatnonzero(empty)   # the samples (UP rows without inputs)
        self.x_rows = np.arange(self.K, dtype=np.int64) if self.src is None else self.src


def solves_used(cmd):
    """Copies of b~ a run packs: solve k of the job (one counter over every timed mode) packs FACT[k % 5]."""
    t = shlex.split(cmd)
    n = int(t[t.index("--solves") + 1]) if "--solves" in t else 1
    modes = [m for m in (t[t.index("--modes") + 1].split(",") if "--modes" in t else ["x"]) if m]
    return max(1, min(len(FACT), n * len(modes)))


def solve_inputs(S, x_seed, valued, used=len(FACT)):
    """run_dld_test.py, the random right-hand side: b~ on the x rows, then the scaled copies (the first `used`)."""
    rng = np.random.default_rng(x_seed)
    b = rng.random(S.K)
    if valued:
        b = b * np.where(rng.random(S.K) < 0.5, -1.0, 1.0)
    if S.src is not None:
        keep = np.zeros(S.K, dtype=bool)
        keep[S.src] = True
        b[~keep] = 0.0
    d = S.d if S.d is not None else 1.0
    bt = (b / d).astype(f32)
    b0 = np.ascontiguousarray(bt[S.x_rows])
    return [(f"b x{f:g}", (b0 * f32(f)).astype(f32)) for f in FACT[:used]]


def mirror_inputs(S, seed, used=len(FACT)):
    """run_mirror.py: b0 (the tables' first x) U(0,1), then b N(0,1) on the samples; the scaled copies of b."""
    src = S.empty_rows
    rng = np.random.default_rng(seed)
    b0 = np.zeros(S.K, dtype=f32)
    b0[src] = rng.random(len(src)).astype(f32)
    b = np.zeros(S.K, dtype=f32)
    b[src] = rng.standard_normal(len(src)).astype(f32)
    xr = S.x_rows
    out = [("b0 (tables' first x)", np.ascontiguousarray(b0[xr]))]
    out += [(f"b x{f:g}", (b[xr] * f32(f)).astype(f32)) for f in FACT[:used]]
    return out


def pca_args(cmd):
    ap = argparse.ArgumentParser(add_help=False)
    for k in ("--name", "--cmaddr", "--runs", "--lanczos", "--prof-steps", "--probe", "--orth", "--ref", "--output",
              "--resid-runs", "--residual-backend", "--lz-gate"):
        ap.add_argument(k)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--npc", type=int, default=10)
    ap.add_argument("--lanczos-seed", type=int)
    ap.add_argument("--orth-seed", type=int, default=77)
    ap.add_argument("--time-iters", type=int, default=0)
    ap.add_argument("--iters", default=None)
    ap.add_argument("--tol", default=None)
    for k in ("--check", "--skip-replay", "--no-resid"):
        ap.add_argument(k, action="store_true")
    args, _rest = ap.parse_known_args(shlex.split(cmd))
    return args


def pca_inputs(n, NPC, cmd, with_check=False):
    """run_pca.py: every vector put_x() packs, in the driver's order, from its one generator (seed 2024) unless
    --lanczos-seed / --orth-seed. The --check vectors go through numpy's QR (LAPACK: bits may depend on the CPU):
    listed by their raw draws only unless with_check (the simulator comparison, on one host)."""
    a = pca_args(cmd)
    NPCR = min(int(a.npc), NPC)
    rng = np.random.default_rng(a.seed)
    out = []
    assert not a.probe, "--probe runs: not handled"
    if a.check:
        raw = rng.standard_normal((n, 2))
        if with_check:
            Q_, _r = np.linalg.qr(np.column_stack([np.ones(n), raw]))
            out += [(f"check V{i}", Q_[:, 1 + i].astype(f32)) for i in range(2)]
        else:
            out.append(("check basis draw (n x 2 float64, before QR)", raw))
        for nf in (0, 2):
            out.append((f"check x0 nf={nf}", rng.standard_normal(n).astype(f32)))
    if a.runs == "none":
        runs = []
    elif a.runs:
        runs = a.runs.split(",")
    else:
        runs = ["default"]
    for ir, _r in enumerate(runs):
        out.append((f"power run {ir}: {NPCR} starts", [rng.standard_normal(n).astype(f32) for _ in range(NPCR)]))
    lz = a.lanczos.split(",") if a.lanczos else []
    for ir, _r in enumerate(lz):
        if a.lanczos_seed is not None:
            st = np.random.default_rng(a.lanczos_seed).standard_normal(n).astype(f32)
            out.append((f"lanczos run {ir} start (seed {a.lanczos_seed})", st))
            if not a.skip_replay:
                out.append((f"lanczos run {ir} replay start (the same)", st))
        else:
            out.append((f"lanczos run {ir} start", rng.standard_normal(n).astype(f32)))
            if not a.skip_replay:
                out.append((f"lanczos run {ir} replay start", rng.standard_normal(n).astype(f32)))
    if a.orth:
        for tok in a.orth.split(","):
            out.append((f"orth {tok} start (seed {a.orth_seed})",
                        np.random.default_rng(a.orth_seed).standard_normal(n).astype(f32)))
    if a.time_iters > 0:
        out.append(("time-iters start", rng.standard_normal(n).astype(f32)))
    if a.prof_steps:
        for spec in [t for t in a.prof_steps.split(",") if t]:
            out.append((f"prof-steps {spec} start", rng.standard_normal(n).astype(f32)))
    return out


# ------------------------------------------------------------------ digest: records -> table
COLS = ["set", "log", "date", "driver", "kind", "graph", "build", "artifact", "role", "vectors", "length", "dtype",
        "seed", "sha256", "checks", "build_config", "cmd"]


def own_build(rec):
    """The run's build directory: the job's own copy (dld_S<S>_<tag>; PCA jobs swap the weights file), else the
    first directory that holds the artifact."""
    own = [d for d in rec["builds"] if os.path.basename(d).endswith("_" + rec["tag"])]
    return own[0] if own else rec["builds"][0]


def cmd_configs(a):
    """Copy each run's build configuration (artifact_path.json: compile parameters, matrix files, plan settings)
    to <out>/<build dir name>.json."""
    import shutil
    os.makedirs(a.out, exist_ok=True)
    done = set()
    for ln in open(a.runs):
        rec = json.loads(ln)
        if not rec["builds"]:
            continue
        b = own_build(rec)
        if b in done:
            continue
        dst = os.path.join(a.out, os.path.basename(b) + ".json")
        assert not os.path.exists(dst) or b in done, f"two build directories named {os.path.basename(b)}"
        shutil.copyfile(os.path.join(b, "artifact_path.json"), dst)
        done.add(b)
    print(f"configs: {len(done)} build configurations -> {a.out}")


def graph_of(art):
    m = art["matrix"]
    return m.get("general") or os.path.relpath(m.get("file") or "?", os.path.expanduser("~"))


def x_seed_of(cmd, art):
    t = shlex.split(cmd)
    if "--x-seed" in t:
        return int(t[t.index("--x-seed") + 1])
    return int(art["matrix"].get("seed", 0) or 0) + 1


def cmd_digest(a):
    recs = [json.loads(ln) for ln in open(a.runs)]
    recs.sort(key=lambda r: (r["artifact"], r["log"]))          # one system load per build
    cache = {}
    rows, bad = [], 0
    for rec in recs:
        base = dict(set=rec["tag"], log=rec["log"], date=rec["date"], driver=rec["driver"], artifact=rec["artifact"],
                    cmd=rec["cmd"])
        if not rec["builds"]:
            rows.append(dict(base, role="(no build dir found for the artifact)", checks="MISSING"))
            bad += 1
            continue
        bdir = own_build(rec)                                # the job's own copy (PCA jobs swap the weights file)
        base["build_config"] = f"builds/{os.path.basename(bdir)}.json"
        art = json.load(open(os.path.join(bdir, "artifact_path.json")))
        others = [json.load(open(os.path.join(d, "artifact_path.json"))) for d in rec["builds"] if d != bdir]

        def _core(m):
            return {k: v for k, v in m.items() if k != "fused_scale"}
        same = all(_core(o["matrix"]) == _core(art["matrix"]) and o.get("plan", {}).get("b_sources") ==
                   art.get("plan", {}).get("b_sources") for o in others)
        base.update(build=os.path.relpath(bdir, os.path.expanduser("~")), graph=graph_of(art))
        try:
            key = (rec["artifact"], json.dumps({k: v for k, v in art["matrix"].items() if k != "fused_scale"},
                                               sort_keys=True))
            if key not in cache:
                cache.clear()                       # one system at a time (memory)
                cache[key] = System(art, a.tree)
            S = cache[key]
            chk = []
            if not same:
                chk.append("WARN builds sharing the artifact differ")
            fs = art["matrix"].get("fused_scale")
            if rec["driver"] in ("run_pca.py", "run_mirror.py") or fs:
                if fs and os.path.exists(str(fs)):
                    if fs not in _WSHA:
                        _WSHA[fs] = file_sha(fs)
                    chk.append(f"weights {os.path.relpath(fs, os.path.expanduser('~'))} sha256 {_WSHA[fs][:16]} "
                               f"(the operator's D; not an input vector)")
                else:
                    chk.append(f"weights {fs} (the operator's D; not an input vector)")
            if art.get("K") is not None:
                chk.append(f"K {'ok' if int(art['K']) == S.K else 'DIFF'}")
            if rec.get("K_log") is not None:
                chk.append(f"K_log {'ok' if rec['K_log'] == S.K else 'DIFF'}")
            for fi in S.files:
                if fi["mtime"] > rec["date"]:
                    chk.append(f"WARN {os.path.basename(fi['path'])} modified {fi['mtime']} after the run")
            items, seed, kind, order = [], None, S.kind, ""
            if rec["driver"] == "run_dld_test.py":
                rl = rec.get("rhs_line") or ""
                if rl.startswith("random"):
                    mm = re.match(r"random (±?)U\(0,1\) on (?:the ([\d,]+) b rows|all ([\d,]+) rows|source rows), "
                                  r"seed (\d+)", rl)
                    assert mm, rl
                    valued = mm.group(1) == "±"
                    seed = x_seed_of(rec["cmd"], art)
                    chk.append(f"seed {'ok' if seed == int(mm.group(4)) else 'DIFF'}")
                    nb = int((mm.group(2) or mm.group(3)).replace(",", ""))
                    chk.append(f"b rows {'ok' if nb == len(S.x_rows) else 'DIFF'}")
                    if S.valued_known is not None and S.valued_known != valued:
                        chk.append("valued DIFF")
                    kind = S.kind + (" valued" if valued else "")
                    items = solve_inputs(S, seed, valued, solves_used(rec["cmd"]))
                    order = "x rows (ascending solver rows with b)"
                elif rl:
                    t = shlex.split(rec["cmd"])
                    f = t[t.index("--rhs") + 1] if "--rhs" in t else rl.split(":")[0]
                    fp = find_input(f, bdir, art)
                    assert fp, f"--rhs {f}: not found"
                    z = np.load(fp)
                    chk.append(f"file {os.path.relpath(fp, os.path.expanduser('~'))} sha256 {file_sha(fp)[:16]}")
                    for r_, lab in enumerate(z["labels"]):
                        xr = np.zeros(S.K, dtype=f32)
                        xr[z["sample_new_ids"]] = z["w"][r_]
                        items.append((f"pygrgl b = S^T w, label {lab}", np.ascontiguousarray(xr[S.x_rows])))
                    kind, order = S.kind, "x rows (ascending solver rows with b)"
                else:
                    t = shlex.split(rec["cmd"])
                    q = [t[t.index(k) + 1] for k in ("--up-queries", "--down-queries") if k in t]
                    assert q, "no --rhs, no queries and no random right-hand side in the log"
                    fp = find_input(q[0], bdir, art)
                    assert fp, f"query archive {q[0]}: not found"
                    z = np.load(fp)
                    V = np.ascontiguousarray(z["vectors"])
                    chk.append(f"file {os.path.relpath(fp, os.path.expanduser('~'))} sha256 {file_sha(fp)[:16]}")
                    items.append((f"genotype queries ({str(z['direction'])}), the archive's vectors", V))
                    kind = S.kind + " query"
                    order = ("genotype order (samples / mutations by GRG id; the driver maps them through "
                             "sample_new_ids / mut_node_new); sha of the whole (queries x n) float32 array")
            elif rec["driver"] == "run_mirror.py":
                t = shlex.split(rec["cmd"])
                seed = int(t[t.index("--seed") + 1]) if "--seed" in t else 5
                items = mirror_inputs(S, seed, solves_used(rec["cmd"]))
                kind, order = "mirror operator", "samples (x rows)"
                chk.append(f"samples = x rows {'ok' if len(S.empty_rows) == len(S.x_rows) else 'DIFF'}")
            elif rec["driver"] == "run_pca.py":
                n = len(S.x_rows)
                if rec.get("n_log") is not None:
                    chk.append(f"samples {'ok' if rec['n_log'] == n else 'DIFF'}")
                NPC = int(art["params"].get("NPC", 0))
                items = pca_inputs(n, NPC, rec["cmd"])
                seed = pca_args(rec["cmd"]).seed
                kind = "PCA / Lanczos"
                order = "samples (x rows)"
                printed = {r: s for r, _sd, s in rec.get("lanczos_start", [])}
                if printed:
                    mine = [v for r_, v in items if r_.startswith("lanczos run 0 start")]
                    ok = mine and all(s == sha(mine[0]) for s in printed.values())
                    chk.append(f"LANCZOS_START {len(printed)} printed: {'ok' if ok else 'DIFF'}")
            else:
                rows.append(dict(base, role=f"driver {rec['driver']}: not handled", checks="MISSING"))
                bad += 1
                continue
            cs = "; ".join(chk)
            if "DIFF" in cs or "MISSING" in cs:
                bad += 1
            for role, v in items:
                if isinstance(v, list):
                    rows.append(dict(base, kind=kind, role=role, vectors=len(v),
                                     length=len(v[0]), dtype=str(v[0].dtype), seed=seed, sha256=sha_many(v),
                                     checks=cs + f"; order {order}; sha of the {len(v)} vectors concatenated"))
                else:
                    if v.ndim == 2:     # queries: (queries, n); the --check basis draw: (n, 2), C order
                        nv, ln = (v.shape[0], v.shape[1]) if role.startswith("genotype") else (v.shape[1], v.shape[0])
                        shp = f"; array {v.shape[0]} x {v.shape[1]} (C order)"
                    else:
                        nv, ln, shp = 1, len(v), ""
                    rows.append(dict(base, kind=kind, role=role, vectors=nv,
                                     length=ln, dtype=str(v.dtype), seed=seed, sha256=sha(v),
                                     checks=cs + f"; order {order}{shp}"))
        except Exception as e:            # noqa: BLE001  (a row that says why, never a silent gap)
            rows.append(dict(base, role="(error)", checks=f"ERROR {type(e).__name__}: {e}"))
            bad += 1
        print(f"{rec['log']}: {rows[-1].get('checks', '')[:120]}", flush=True)
    rows.sort(key=lambda r: (r["log"], ))
    with open(a.out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")
    print(f"digest: {len(recs)} runs, {len(rows)} rows, {bad} runs with a DIFF / MISSING / ERROR -> {a.out}")


# ------------------------------------------------------------------ expect: one build + command (vs draw_log.py)
def cmd_expect(a):
    art = json.load(open(os.path.join(a.build, "artifact_path.json")))
    S = System(art, a.tree)
    if a.driver == "run_dld_test.py":
        m = re.search(r"--x-seed (\d+)", a.cmd)
        seed = int(m.group(1)) if m else int(art["matrix"].get("seed", 0) or 0) + 1
        items = solve_inputs(S, seed, a.valued, solves_used(a.cmd))
    elif a.driver == "run_mirror.py":
        m = re.search(r"--seed (\d+)", a.cmd)
        items = mirror_inputs(S, int(m.group(1)) if m else 5, solves_used(a.cmd))
    else:
        items = pca_inputs(len(S.x_rows), int(art["params"].get("NPC", 0)), a.cmd, with_check=True)
    for role, v in items:
        for i, x in enumerate(v if isinstance(v, list) else [v]):
            print(f"EXPECT\t{role}{'' if not isinstance(v, list) else f' [{i}]'}\t{len(x)}\t{sha(x)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd_", required=True)
    s = sp.add_parser("scan")
    s.add_argument("--logs", required=True)
    s.add_argument("--since", default="20261213")
    s.add_argument("--roots", nargs="+", required=True)
    s.add_argument("--out", required=True)
    d = sp.add_parser("digest")
    d.add_argument("--runs", required=True)
    d.add_argument("--tree", required=True, help="a driver tree's trsv/dld (dld_matrix for lap2d factors)")
    d.add_argument("--out", required=True)
    e = sp.add_parser("expect")
    e.add_argument("--build", required=True)
    e.add_argument("--driver", required=True)
    e.add_argument("--cmd", default="")
    e.add_argument("--tree", required=True)
    e.add_argument("--valued", action="store_true")
    c = sp.add_parser("configs")
    c.add_argument("--runs", required=True)
    c.add_argument("--out", required=True, help="directory for <build dir name>.json")
    a = ap.parse_args()
    {"scan": cmd_scan, "digest": cmd_digest, "expect": cmd_expect, "configs": cmd_configs}[a.cmd_](a)


if __name__ == "__main__":
    main()
