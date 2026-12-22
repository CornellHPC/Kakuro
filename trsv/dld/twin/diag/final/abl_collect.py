"""abl_collect.py <abl dir> [pred.txt]: the ablation ladder table (§eval-ablation, §eval-prior) from the chip runs of
the ladder jobs (REPRODUCE.md §3). Per rung: CHUNK and bytes per PE of the build, the chip median, min and max over the timed
solves (dld_times.npz 'solves' = the barrier'd solves: max over PEs per solve; v1 builds: the RESULT
line's cycles_max), the step from the rung before (x and %), the speedup over the v1 rung, the sealed lane
prediction (twin/pred/sealed_abl_388c964.txt; error %) and bound P (measured / P), and the model term the rung changes. Markdown on stdout.
A bo0 rung (bo at its own auto CHUNK; built only when the unreduced group's common CHUNK is not 1024) is listed after
bo when it ran: the step bo -> bo0 is then the CHUNK alone, and fill's step starts from bo0.
Square builds only (no auxiliary-row rung).
After the ladders: the operator per application (two solves, fused, stored once: results_op.txt), power
iteration against Lanczos (the qT_*_eig logs) and the reproducibility hashes (repro.txt).
"""
import json
import os
import re
import sys

import numpy as np

O = sys.argv[1]
PRED = sys.argv[2] if len(sys.argv) > 2 else os.path.join(O, "pred.txt")
HW = os.path.join(O, "hw")
LADDERS = {
    "chr21 400k, solve": ["abl21_v1", "abl21_base", "abl21_merge", "abl21_pk", "abl21_bo", "abl21_bo0", "abl21_fill",
                          "abl21_coll", "abl21_place", "abl21_win", "abl21_align", "abl21_go"],
    "chr1 400k, solve": ["abl_chr1f_v1", "abl_chr1f_base", "abl_chr1f_merge", "abl_chr1f_pk", "abl_chr1f_bo",
                         "abl_chr1f_bo0", "abl_chr1f_fill", "abl_chr1f_coll", "abl_chr1f_place", "abl_chr1f_win",
                         "abl_chr1f_align", "abl_chr1f_go"],
    "prior map (Taylor & Olson) vs ours": ["abl21_prior", "abl21_bo", "abl21_go", "abl_chr1f_prior", "abl_chr1f_bo",
                                           "abl_chr1f_go", "abl_kgp_prior", "abl_kgp_bo", "abl_kgp_ours"],
    "operator (chr21 red128_c8, chr1 red64_c10, 1000G chr1)": ["op21_up", "op21_dn", "op21_fused", "op_chr1f_up",
                                                                "op_chr1f_dn", "op_chr1f_fused", "op_kgp_dn"],
}
# what each rung adds, and the term of the lane model (streams at the opbench rate + applies of a lane's busiest PE +
# per-round fixed + start / finish) it acts on
TERM = {
    "v1": "2D-cyclic block solve, one level per round (v1 model: levels x (map + S hops))",
    "base": "two-phase reduce + pieces: row-stream length S -> G + S/G, rounds of CHUNK rows (lane model: = pk's prediction)",
    # merge, pk, go: the lane model has NO term that tells these rungs from the one before (its constants were
    # fitted on kernels that have them; base = merge = pk and align = go in abl_pred). align HAS one: the start
    # stagger (the ladder predictions pass --stagger 0,0 for an aligned build; earlier, place =
    # align = go came out equal because no call passed it).
    # The column says so; the chip's step is the measurement, the model's number is the neighbour's.
    "merge": "stream merging, double buffering, auto zero: streams per lane, per-round fixed (lane model: no term, = pk's prediction)",
    "pk": "packed index tables: apply per nonzero, one index load (lane model: the fitted kernels' form)",
    # pk -> bo: the ladder predictions change the lane constant set (sdk210 -> the byte-offset fit) AND the floor set here, so
    # the model column does not attribute this step (it even says bo slower than pk on chr1); and a twin what-if
    # missed both apply-cost changes (byte offsets, MAP2). The step column (chip) is the attribution.
    "bo": "byte-offset @map: apply 17 -> 15 per nonzero, pack 7 -> 6 per slot (MEASURED step only: the model's "
          "constant set and floors change at this rung, its column does not attribute the step)",
    "bo0": "CHUNK only (bo at its own auto CHUNK)",
    "fill": "exact reduction, fill 128: rows K and rounds",
    "coll": "collapse: rows and nonzeros of the cut levels",
    "place": "placement: applies of the busiest PE per lane, stream lengths",
    "win": "window: overlap of consecutive rounds",
    "align": "aligned start: the launch stagger over the wafer (lane model: stagger 2.55, 2.15 per PE -> 0)",
    "go": "on-wafer go wave: a start that does not depend on the host launch (lane model: no term, = align's prediction)",
    "prior": "rows in level order dealt cyclically, one level per round",
    "ours": "final build",
    "up": "UP solve alone", "dn": "DOWN solve alone", "fused": "G D G^T as one system",
}


def build(name):
    for kind in ("dld", "trsv"):
        f = os.path.join(HW, f"{kind}_S755_{name}", "artifact_path.json")
        if os.path.exists(f):
            a = json.load(open(f))
            pl = a.get("plan", a)
            b, lg = "", os.path.join(O, f"build_{name}.out")          # hw_io.sh: "device bytes/PE (...): 24,386 of 49,152"
            if os.path.exists(lg):
                m = re.findall(r"device bytes/PE[^:]*: ([0-9,]+)", open(lg).read())
                b = m[-1] if m else ""
            return str(pl.get("chunk", "")), b
    return None


def chip(name):
    f = os.path.join(HW, f"dld_S755_{name}", "dld_times.npz")
    if os.path.exists(f):
        s = np.load(f)["solves"].astype(np.int64).max(axis=1)
        return int(np.median(s)), int(s.min()), int(s.max()), len(s)
    lg = os.path.join(O, f"run_{name}.out")
    if os.path.exists(lg) and os.path.isdir(os.path.join(HW, f"trsv_S755_{name}")):
        c = re.findall(r"cycles_max=([0-9]+)", open(lg).read())
        if c:
            v = [int(x) for x in c]
            return int(np.median(v)), min(v), max(v), len(v)
    return None


pred = {}
if os.path.exists(PRED):
    for ln in open(PRED):
        p = ln.strip().split(",")
        if p[0] == "ABL_PRED":
            pred[p[1]] = (p[2], p[3], p[4], p[5] if len(p) > 5 else "")
for title, names in LADDERS.items():
    ladder = title.endswith("solve")
    print(f"\n### {title}\n")
    print("| rung | CHUNK | B / PE | chip median (min–max, n) | step | vs v1 | model | model err | P | chip / P | adds (model term) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    prev = v1 = None
    for n in names:
        b = build(n)
        if b is None and (n.endswith("_bo0") or n == "abl21_win"):
            continue                                       # not needed: the group's CHUNK is 1024; chr21's window
                                                           # rung exists only in the one-job ladder (= place build)
        c = chip(n)
        mdl, lt, pb, note = pred.get(n, ("", "", "", ""))
        ch, by = b if b else ("", "")
        term = TERM.get(n.rsplit("_", 1)[-1], "")
        prov = " (prov.)" if "PROVISIONAL" in note else ""
        if c is None:
            print(f"| {n} | {ch} | {by} | {'built, not run' if b else 'not built'} | | | {mdl} {lt} | | {pb}{prov} | | {term} |")
            continue
        med, lo, hi, k = c
        step = f"{prev / med:.2f}x ({100 * (med - prev) / prev:+.1f} %)" if prev and ladder else ""
        if n.endswith("_v1"):
            v1 = med
        vs = f"{v1 / med:.2f}x" if v1 else ""
        err = f"{100 * (int(lt) - med) / med:+.1f} %" if lt.isdigit() else ""
        cp = f"{med / int(pb):.2f}" if pb.isdigit() else ""
        print(f"| {n} | {ch} | {by} | {med:,} ({lo:,}–{hi:,}, {k}) | {step} | {vs} | {mdl} {lt} | {err} | {pb}{prov} | {cp} | {term} |")
        prev = med


# ---- operator per application, eigensolver, reproducibility -------------------------------------------
# Sources: abl/results_op.txt ("== <name> (result)" blocks of the operator jobs; op* blocks name the launcher's log after "->",
# qT_*_e2e blocks hold run_mirror.py's RESULT_MIRROR_IO lines, qT_*_eig headers end with the log of run_pca.py) and
# abl/repro.txt (the reproducibility reruns). Kernel time at 750 MHz (the paper's clock), cycles = median of the 12 barrier'd solves.
MHZ = 750.0


def kv(line):
    d = {}
    for f in line.strip().split(","):
        if "=" in f:
            k, v = f.split("=", 1)
            d[k] = v
    return d


def fl(d, k):
    try:
        return float(d.get(k, "nan"))
    except ValueError:
        return float("nan")


def blocks(path):
    """-> name -> (header line, [stripped lines]) of the LAST block of each name"""
    B, cur = {}, None
    if not os.path.exists(path):
        return B
    for ln in open(path, errors="replace"):
        if ln.startswith("== "):
            cur = ln.split()[1]
            B[cur] = (ln.strip(), [])
        elif cur:
            B[cur][1].append(ln.strip())
    return B


def seqs(lines, key):
    return {kv(x).get("seq", "?"): kv(x) for x in lines if x.startswith(key + ",")}


def full_log(hdr, lines):
    for x in [hdr] + lines:
        m = re.search(r"(/\S+\.log)", x)
        if m and os.path.exists(m.group(1)):
            return [y.strip() for y in open(m.group(1), errors="replace")]
    return []


def checks(S):
    return ",".join(f"{s}:{d.get('checked', '?')}" for s, d in sorted(S.items()))


BO = blocks(os.path.join(O, "results_op.txt"))
OPS = {"chr21 400k (red128_c8)": ("op21_up", "op21_dn", "op21_fused", "qT_c21mir"),
       "chr1 400k (red64_c10)": ("op_chr1f_up", "op_chr1f_dn", "op_chr1f_fused", "qT_chr1r64mir")}


def op_row(label, cyc, s1, s8, dev, by, chk, qnote=""):
    """s1 / s8: the one-at-a-time and the 8-queued RESULT lines (dicts), dev: complete in device layout (ms)"""
    mb = fl(s1, "x_MB") + fl(s1, "y_MB")
    return (f"| {label} | {cyc:,.0f} | {cyc / (MHZ * 1e3):.3f} | {mb:.2f} | {fl(s1, 'io_median_ms'):.3f} | "
            f"{fl(s8, 'io_median_ms'):.3f} | {fl(s1, 'pack_ms') + fl(s1, 'unpack_ms'):.3f} | "
            f"{fl(s1, 'complete_median_ms'):.3f} | {fl(s8, 'complete_median_ms'):.3f}{qnote} | {dev} | {by} | {chk} |")


def mir_bytes(n):
    """the stored-once builds are pbatchF's (final/workpf/build_<n>.out, final/hwpf/dld_S755_<n>)"""
    F = os.path.dirname(os.path.abspath(O))
    lg, ar = os.path.join(F, "workpf", f"build_{n}.out"), os.path.join(F, "hwpf", f"dld_S755_{n}", "artifact_path.json")
    m = re.findall(r"device bytes/PE[^:]*: ([0-9,]+)", open(lg).read()) if os.path.exists(lg) else []
    ch = ""
    if os.path.exists(ar):
        a = json.load(open(ar))
        ch = a.get("plan", a).get("chunk", "")
    return (m[-1] if m else "") + (f" (CHUNK {ch}, with the PCA / Lanczos kernel)" if ch else "")


def add(a, b):
    return {k: str(fl(a, k) + fl(b, k)) for k in ("x_MB", "y_MB", "io_median_ms", "pack_ms", "unpack_ms",
                                                  "complete_median_ms")}


if BO:
    print("\n### operator G D Gᵀ w per application: two solves → fused → stored once\n")
    print("Kernel = median over 12 barrier'd launches (max over PEs), ms at 750 MHz. Link = median per application of "
          "H2D + launch + D2H, one at a time (`nbr1`) and with 8 queued (`nbr8`; stored once: `plr8`, device layout). "
          "Two solves: the sum of the UP and the DOWN launch (the host's scaling by D between them is not timed). "
          "Device layout: the output array is the next input array (`opr` / `opr1`), no host pack or unpack.\n")
    for title, (up, dn, fu, mi) in OPS.items():
        print(f"**{title}**\n")
        print("| form | kernel cycles | kernel ms | MB per application (in + out) | link, one at a time ms | "
              "link, 8 queued ms | pack + unpack ms | complete, one ms | complete, queued ms | "
              "complete, device layout ms | B / PE | checks |")
        print("|---" * 12 + "|")
        R = {}
        for n in (up, dn, fu):
            if n not in BO or chip(n) is None:
                continue
            S = seqs(full_log(*BO[n]), "RESULT_SOLVE")
            b = build(n)
            R[n] = (chip(n)[0], S, b[1] if b else "", checks(S))
        for n, lab in ((up, "UP solve (Gᵀ w)"), (dn, "DOWN solve (G v)")):
            if n in R:
                c, S, by, chk = R[n]
                print(op_row(lab, c, S.get("nbr1", {}), S.get("nbr8", {}), "", by, chk))
        if up in R and dn in R:
            print(op_row("**two solves** (UP + DOWN)", R[up][0] + R[dn][0],
                         add(R[up][1].get("nbr1", {}), R[dn][1].get("nbr1", {})),
                         add(R[up][1].get("nbr8", {}), R[dn][1].get("nbr8", {})), "", "two builds", ""))
        if fu in R:
            c, S, by, chk = R[fu]
            print(op_row("**fused** (one system of 2K rows)", c, S.get("nbr1", {}), S.get("nbr8", {}),
                         f"{fl(S.get('opr', {}), 'complete_median_ms'):.3f}", by, chk))
        if mi + "_e2e" in BO:
            S = seqs(BO[mi + "_e2e"][1], "RESULT_MIRROR_IO")
            if S:
                print(op_row("**stored once** (DOWN on UP's tables)", fl(S.get("bar", {}), "rep_cycles_median"),
                             S.get("nbr1", {}), S.get("plr8", {}),
                             f"{fl(S.get('opr1', {}), 'complete_median_ms'):.3f}", mir_bytes(mi), checks(S),
                             qnote=" (device layout)"))
        print()

    print("### eigensolver: power iteration vs Lanczos, 30 PCs, on the stored-once operator\n")
    print("| genome | method | operator applications | launches | wall s | ms per step | max relative error of the "
          "30 eigenvalues | max residual | status |")
    print("|---" * 9 + "|")
    for title, (_, _, _, mi) in OPS.items():
        if mi + "_eig" not in BO:
            continue
        L = full_log(*BO[mi + "_eig"])
        pw = [x for x in L if x.startswith("RESULT_PCA,")]
        lz = [x for x in L if x.startswith("RESULT_LANCZOS,")]
        # run_pca.py's power iteration runs "steps/launch" steps per launch (its settings line; every PC's iteration
        # count is a multiple of it): RESULT_PCA has no launches field
        m = [re.search(r"steps/launch=(\d+)", x) for x in L if "steps/launch=" in x]
        spl = int(m[0].group(1)) if m and m[0] else 0
        for x in pw:
            d = kv(x)
            nl = f"{int(d['steps']) // spl} ({spl} steps per launch)" if spl and d.get("steps", "").isdigit() else ""
            print(f"| {title} | power iteration (tol {d.get('tol')}) | {d.get('steps')} | {nl} | "
                  f"{fl(d, 'pca_s'):.4f} | {fl(d, 'ms_per_step'):.4f} | {d.get('max_lam_rel')} | {d.get('max_resid')} | "
                  f"{x.rsplit(',', 1)[-1]} |")
        for x in lz:
            d = kv(x)
            sp = f", **{fl(kv(pw[0]), 'pca_s') / fl(d, 'pca_s'):.1f}x**" if pw else ""
            print(f"| {title} | Lanczos (tol {d.get('tol')}, {d.get('steps_per_launch')} steps per launch) | "
                  f"{d.get('steps')} | {d.get('launches')} | {fl(d, 'pca_s'):.4f} (Lanczos {fl(d, 'lanczos_s'):.4f} + "
                  f"Ritz {fl(d, 'ritz_s'):.4f}){sp} | {fl(d, 'ms_per_step'):.4f} | {d.get('max_lam_rel')} | "
                  f"{d.get('max_resid')} | {x.rsplit(',', 1)[-1]}, converged={d.get('converged')} |")
    print()

RP = os.path.join(O, "repro.txt")
if os.path.exists(RP):
    rows = [x.strip().split(",") for x in open(RP) if x.startswith("REPRO,")]
    if rows:
        print("### reproducibility: the same build in separate jobs, sha1 of the first solve's raw output\n")
        print("| run | words | sha1, raw device array | sha1, gathered outputs | equal to the build's other job |")
        print("|---|---|---|---|---|")
        H = {}
        for p in rows:
            H.setdefault(p[1].rsplit("_", 1)[0], []).append((p[1], kv(",".join(p))))
        for b, v in H.items():
            raw = [d.get("first_raw") for _, d in v]
            same = len(v) > 1 and all(raw) and len(set(raw)) == 1
            for n, d in v:
                print(f"| {n} | {d.get('words', '')} | {d.get('first_raw', 'no line')} | {d.get('first_outputs', '')} | "
                      f"{'yes' if same else ('only one job so far' if len(v) < 2 else 'NO')} |")
        print("\nWithin a job every repeated solve is checked bit for bit against the first one (the right-hand sides "
              "are the first one times 1, 2, 0, 0.5, 4: exact in float32): `checked=PASS` above.")
