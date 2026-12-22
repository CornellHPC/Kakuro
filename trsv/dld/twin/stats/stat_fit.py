#!/usr/bin/env python3
"""stat_fit.py — closed-form cycle models of the DLD square solve from graph statistics, leave-one-genome-out.

    python3 stat_fit.py [--features stat_features.csv] [--targets stat_targets.csv] [--chip q_launch.log]
                        [--target record|new|best] [--out stat_fit.json]

Inputs
  stat_features.csv   one row per build / matrix (stat_features.py)
  stat_targets.csv    chip cycles of record for the same matrix + schedule (aligned-start squares, an earlier
                      kernel, appliance builds), and the lane model's prediction written before those runs
  q_launch.log        optional: "CHIP,<name>,...,max_median=<cycles>" lines of the fresh 12-solve runs; --target new uses only those, best prefers them, record ignores them

Models (S = grid side, CHUNK = piece length; every model is linear in <= 4 constants, least squares on relative
error, fitted with all builds of one genome left out, then scored on them):
  statistics of the system the kernel solves (levels L, rows per level n_l, edges):
    S1  T = c0 + cL L + cK K/S + cE nnz/S^2
    S2  T = cL L + cK K/S + cE nnz/S^2                       (no intercept)
    S3  T = cP P + cK K/S + cE nnz/S^2,   P = sum_l ceil(n_l / (S CHUNK))   (pieces a lane streams)
    S4  T = c0 + cK K/S + cE nnz/S^2
    S6  T = cL L + c1 W1 + c2 W2 + cE nnz/S^2,   W1 = sum_l min(n_l/S, CHUNK), W2 = sum_l max(n_l/S - CHUNK, 0):
        the first piece of a level on a lane runs at the latency rate (its pack, reduce, local solve and multicast
        follow each other), the later pieces of the level at the lane's cycle time (they overlap)
    S7  the same with the split at CHUNK / 2
    S8  T = cL L + c1 W1 + c2 W2 + 16.67 A0 + cA A1,   A0 = out-edges of level 0 / S^2 (applied alone, at the measured
        apply cost), A1 = the other nonzeros / S^2 (applied under running streams)
    S9  T = cL L + c1 W1 + c2 W2 + 16.67 nnz/S^2       (three fitted constants)
  statistics of the original GRG (what a GPU solves; the reduction and the schedule are inside the constants):
    O1  T = c0 + cK oK/S + cE onnz/S^2
    O2  T = c0 + cL oL + cK oK/S + cE onnz/S^2
  one statistic of the schedule added to S2 (NOT graph statistics alone: needs the placement):
    X:<stat>  T = S2 + cX <stat>
  physics with no fitted constant (lane-model constants of record, for the size of the bias only):
    F0  T = 3.31 K/S + 0.9465 * 16.08 nnz/S^2 + L (901.5 + (S/G) * 80)

  the per-level model (stat_model.py: R = knee form, RL = log form), fitted on the round lengths of the runs with
  per-PE round stamps (--rounds stat_chip_rounds.csv, builds without the event log) and on the totals:
    R   T = sum_l [t0 + c1 min(w_l, w0) + c2 max(w_l - w0, 0) + cA a_l] - (cA - 16.67) a_0 + t_end
    R+<stat>  the same with a schedule statistic in place of a_l for l >= 1 (the busiest PE's nonzeros of the round)
  the v1 statistics model (trsv/predict_trsv.predict_analytic: K, nnz, levels, leaves; written for the v1 kernel)

Prints per model the constants on all builds, the leave-one-genome-out error of every build and mean / max |error|;
writes the tables and the chosen model's constants ("model": R with --form knee --w0 512) to --out for stat_model.py
and gpu_map.py. Re-run after new chip runs: scp the usernode's stats/features.csv, stats/chip_rounds.csv and
hw/q_launch.log here (stat_features.csv, stat_chip_rounds.csv, --chip) and use --target best."""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C_MAP_LANE = 16.08                      # the lane model's apply cost per nonzero (lane_fit.py), for held-out folds
# the v1 kernel on the CS-3, S = 755: genome -> (chip cycles, CHUNK)
V1_CHIP = {"chr1": (650752, 2048), "chr21": (342680, 1024)}
sys.path.insert(0, HERE)
import stat_model as SM  # noqa: E402


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def lst(v):
    return [float(x) for x in v.split(";")] if v else []


def load(features, targets, chip, which):
    F = {r["name"]: r for r in csv.DictReader(open(features))}
    T = {r["name"]: r for r in csv.DictReader(open(targets))}
    new = {}
    if chip and os.path.exists(chip):
        for line in open(chip):
            line = line.strip()
            if line.startswith("CHIP,"):
                p = line.split(",")
                kv = dict(x.split("=") for x in p[2:] if "=" in x)
                new[p[1]] = float(kv["max_median"])          # a later line of the same build replaces the earlier
    rows = []
    for n, t in T.items():
        if n not in F:
            continue
        f = F[n]
        rec = num(t["chip_record_aligned"])
        nw = new.get(n)
        y = {"record": rec, "new": nw, "best": nw if nw is not None else rec}[which]
        if y is None:
            continue
        S, CH = float(f["S"]), float(f["CHUNK"])
        nl = lst(f["rows_lvl"])
        d = dict(name=n, genome=f["genome"], prefix=f["prefix"], y=y, rec=rec, new=nw, lane=num(t["lane_pred_aligned"]),
                 S=S, K=float(f["K"]), nnz=float(f["nnz"]), L=float(f["L"]),
                 KS=float(f["K"]) / S, ES=float(f["nnz"]) / S ** 2,
                 P=sum(math.ceil(x / (S * CH)) for x in nl),
                 Wlo=sum(min(x / S, CH) for x in nl), Whi=sum(max(x / S - CH, 0.0) for x in nl),
                 Wlo2=sum(min(x / S, CH / 2) for x in nl), Whi2=sum(max(x / S - CH / 2, 0.0) for x in nl),
                 w_lvl=[x / S for x in nl], a_lvl=[x / S ** 2 for x in lst(f.get("oute_lvl", ""))],
                 A0=lst(f["oute_lvl"])[0] / S ** 2, A1=sum(lst(f["oute_lvl"])[1:]) / S ** 2,
                 oK=num(f.get("o_K")), onnz=num(f.get("o_nnz")), oL=num(f.get("o_L")), oblocks=num(f.get("o_blocks")),
                 outputs=num(f.get("outputs")))
        if d["oK"]:
            d["oKS"], d["oES"] = d["oK"] / S, d["onnz"] / S ** 2
        if f.get("NR"):
            d.update(NR=float(f["NR"]), lane_max=sum(lst(f["lane_max_rnd"])), pieces=sum(lst(f["pieces_rnd"])),
                     pieces_mean=sum(lst(f["pieces_mean_rnd"])), pe_max=float(f["pe_nnz_max"]), pe_p99=float(f["pe_nnz_p99"]),
                     pe_rnd_max=sum(lst(f["pe_rnd_max"])), pe_rnd_p99=sum(lst(f["pe_rnd_p99"])),
                     lane_nnz_max=float(f["lane_nnz_max"]) / S, class_rows_max=float(f["class_rows_max"]),
                     MAX_NNZ=float(f["MAX_NNZ"]), MAX_SLOTS=float(f["MAX_SLOTS"]), MAX_CH=float(f["MAX_CH"]),
                     lane_p99=sum(lst(f["lane_p99_rnd"])),
                     pe_p99_rnd=lst(f["pe_rnd_p99"]), pe_max_rnd=lst(f["pe_rnd_max"]))
        rows.append(d)
    return rows


MODELS = {
    "S1": ["one", "L", "KS", "ES"],
    "S2": ["L", "KS", "ES"],
    "S3": ["P", "KS", "ES"],
    "S4": ["one", "KS", "ES"],
    "S6": ["L", "Wlo", "Whi", "ES"],
    "S7": ["L", "Wlo2", "Whi2", "ES"],
    "S8": ["L", "Wlo", "Whi", "A1"],
    "S9": ["L", "Wlo", "Whi"],
    "O1": ["one", "oKS", "oES"],
    "O2": ["one", "oL", "oKS", "oES"],
}
# terms with a measured constant (not fitted): the apply of the level-0 columns runs alone (no stream to overlap) at the
# apply cost per nonzero: (18,588 - 9,772) / (720.5 - 191.5) = 16.67 cycles per nonzero of the mean PE from round 0 of
# the two builds with round stamps (chr1, chr21); lane model C_MAP 16.08, SpMV @map 16-18
C_APPLY = 16.67
FIXED = {"S8": [("A0", C_APPLY)], "S9": [("ES", C_APPLY)]}
XSTATS = ["lane_max", "lane_p99", "pieces", "pieces_mean", "pe_max", "pe_p99", "pe_rnd_max", "pe_rnd_p99", "lane_nnz_max",
          "class_rows_max", "MAX_NNZ", "MAX_SLOTS", "MAX_CH"]


def design(rows, cols):
    return np.array([[1.0 if c == "one" else r[c] for c in cols] for r in rows], dtype=np.float64)


def offset(rows, fixed):
    return np.array([sum(k * r[c] for c, k in fixed) for r in rows]) if fixed else np.zeros(len(rows))


def fit(rows, cols, fixed=None):
    """Least squares on the relative error: minimise sum ((X c + fixed - y) / y)^2."""
    X = design(rows, cols)
    y = np.array([r["y"] for r in rows])
    c, *_ = np.linalg.lstsq(X / y[:, None], 1.0 - offset(rows, fixed) / y, rcond=None)
    return c


def loo(rows, cols, fixed=None):
    """Each genome's builds predicted by the fit on the other genomes. Returns {name: relative error}."""
    out = {}
    for g in sorted({r["genome"] for r in rows}):
        tr = [r for r in rows if r["genome"] != g]
        te = [r for r in rows if r["genome"] == g]
        if len(tr) < len(cols) + 1:
            continue
        c = fit(tr, cols, fixed)
        for r, p in zip(te, design(te, cols) @ c + offset(te, fixed)):
            out[r["name"]] = p / r["y"] - 1.0
    return out


def summary(err):
    a = np.abs(np.array(list(err.values())))
    return a.mean(), a.max()


def main():
    features = _opt("--features", f"{HERE}/stat_features.csv")
    targets = _opt("--targets", f"{HERE}/stat_targets.csv")
    chip = _opt("--chip", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "perfmodel/hw/q_launch.log"))
    which = _opt("--target", "record")
    global _opt_rounds, _opt_form, _opt_w0
    _opt_rounds = _opt("--rounds", f"{HERE}/stat_chip_rounds.csv")
    _opt_form = _opt("--form", "knee")
    _opt_w0 = _opt("--w0", "512")
    out = _opt("--out", f"{HERE}/stat_fit.json")
    rows = load(features, targets, chip, which)
    sched = [r for r in rows if "NR" in r]
    print(f"{len(rows)} builds of {len({r['genome'] for r in rows})} genomes, target = {which} "
          f"({sum(r['new'] is not None for r in rows)} with a fresh run of this branch)")
    print(f"{'name':18s} {'prefix':18s} {'K':>10s} {'nnz':>11s} {'L':>3s} {'K/S':>7s} {'nnz/S2':>7s} {'chip':>8s} {'new':>8s}")
    for r in rows:
        print(f"{r['name']:18s} {r['prefix']:18s} {r['K']:10.0f} {r['nnz']:11.0f} {r['L']:3.0f} {r['KS']:7.0f} {r['ES']:7.0f} "
              f"{r['y']:8.0f} {('%8.0f' % r['new']) if r['new'] else '       -'}")
    res = {}
    print("\nmodel  constants (all builds) | leave-one-genome-out: mean |err|  max |err|   (n)")
    for m, cols in MODELS.items():
        use = [r for r in rows if all(c == "one" or r.get(c) is not None for c in cols)]
        fx = FIXED.get(m)
        c = fit(use, cols, fx)
        e = loo(use, cols, fx)
        mean, mx = summary(e)
        ins = design(use, cols) @ c + offset(use, fx)
        insample = {r["name"]: p / r["y"] - 1.0 for r, p in zip(use, ins)}
        res[m] = dict(cols=cols, c=c.tolist(), fixed=fx or [], loo=e, insample=insample, mean=mean, max=mx, n=len(use))
        print(f"  {m:3s}  " + "  ".join(f"{k}={v:.4g}" for k, v in zip(cols, c)) + ("  [" + ", ".join(f"{k}={v}" for k, v in fx) + " fixed]" if fx else "")
              + f" | {100 * mean:5.2f} %  {100 * mx:5.2f} %  ({len(use)})")
    # physics with the constants of record, nothing fitted
    f0 = {r["name"]: (3.306 * r["KS"] + 0.9465 * 16.08 * r["ES"] + r["L"] * (901.5 + 755 / 27 * 80)) / r["y"] - 1 for r in rows}
    mean, mx = summary(f0)
    res["F0"] = dict(loo=f0, mean=mean, max=mx, n=len(rows))
    print(f"  F0   (no fit)  | {100 * mean:5.2f} %  {100 * mx:5.2f} %  ({len(rows)}); signed mean {100 * np.mean(list(f0.values())):+.2f} %")
    # the lane model of record (needs matrix + schedule), predictions written before the runs
    ln = {r["name"]: r["lane"] / r["rec"] - 1 for r in rows if r["lane"] and r["rec"]}
    if ln:
        mean, mx = summary(ln)
        res["lane"] = dict(loo=ln, mean=mean, max=mx, n=len(ln))
        print(f"  lane model of record (matrix + schedule; against the records) | {100 * mean:5.2f} %  {100 * mx:5.2f} %  ({len(ln)}); "
              f"signed mean {100 * np.mean(list(ln.values())):+.2f} %")
    # one schedule statistic added to S2, on the builds that have a schedule here
    if len(sched) >= 6:
        base = loo(sched, MODELS["S2"])
        bm, bx = summary(base)
        print(f"\none schedule statistic added to S2 (builds with a schedule here: {len(sched)}; S2 alone on them: "
              f"{100 * bm:.2f} % mean, {100 * bx:.2f} % max)")
        xs = []
        for x in XSTATS:
            e = loo(sched, MODELS["S2"] + [x])
            m_, x_ = summary(e)
            xs.append((m_, x_, x))
            res["X:" + x] = dict(cols=MODELS["S2"] + [x], loo=e, mean=m_, max=x_, n=len(sched))
        for m_, x_, x in sorted(xs):
            print(f"  + {x:15s} {100 * m_:5.2f} %  {100 * x_:5.2f} %")
        # the schedule's own three statistics instead of the graph's
        for nm, cols in (("Q1", ["NR", "lane_max", "pe_rnd_max"]), ("Q2", ["NR", "lane_max", "ES"]), ("Q3", ["pieces", "lane_max", "ES"])):
            e = loo(sched, cols)
            m_, x_ = summary(e)
            res[nm] = dict(cols=cols, c=fit(sched, cols).tolist(), loo=e, mean=m_, max=x_, n=len(sched))
            print(f"  {nm} = {' + '.join(cols)}: {100 * m_:5.2f} %  {100 * x_:5.2f} %")
    # ---- the per-level model
    rpath = _opt_rounds
    rounds, tends, tend_of = {}, [], {}
    if rpath and os.path.exists(rpath):
        for r in csv.DictReader(open(rpath)):
            if int(r["PROF"]) == 0:
                rounds[r["name"]] = lst(r["round_len"])
                tends.append(float(r["total"]) - float(r["end_mean"]))
                tend_of[r["name"]] = tends[-1]
    t_end = float(np.median(tends)) if tends else 1400.0
    B = [dict(name=r["name"], genome=r["genome"], w=np.array(r["w_lvl"]), a=np.array(r["a_lvl"]), y=r["y"]) for r in rows]

    def r_eval(B, form, w0):
        c = SM.fit(B, {n: v for n, v in rounds.items()}, form, w0, t_end)
        ins = {b["name"]: SM.predict_build(b, c)[0] / b["y"] - 1 for b in B}
        er = []
        for b in B:
            if b["name"] in rounds:
                t = SM.predict_build(b, c)[1]
                rl = np.array(rounds[b["name"]])
                er += list(t[:len(rl)] / rl - 1)
        lo = {}
        for g in sorted({b["genome"] for b in B}):
            tr = [b for b in B if b["genome"] != g]
            rtr = {n: v for n, v in rounds.items() if n in {b["name"] for b in tr}}
            # nothing of the held-out genome: t_end from the remaining stamped runs; cA0 (measured from the pair of
            # stamped runs) falls back to the lane model's C_MAP when the pair is broken
            te = float(np.median([tend_of[n] for n in rtr])) if rtr else t_end
            ca0 = SM.CA0 if len(rtr) == len(rounds) else C_MAP_LANE
            cc = SM.fit(tr, rtr, form, w0, te, cA0=ca0)
            for b in B:
                if b["genome"] == g:
                    lo[b["name"]] = SM.predict_build(b, cc)[0] / b["y"] - 1
        return c, ins, np.abs(np.array(er)) if er else np.zeros(1), lo

    print(f"\nper-level model (stat_model.py); round stamps of {sorted(rounds)}; t_end = {t_end:.0f}")
    print("  form    w0 |    t0     c1     c2     cA | totals in-sample mean / max | rounds mean / max | leave-one-genome-out mean / max")
    for form, w0 in (("knee", 256), ("knee", 350), ("knee", 512), ("knee", 700), ("knee", 1024), ("log", 300)):
        c, ins, er, lo = r_eval(B, form, w0)
        mi, xi = summary(ins)
        ml, xl = summary(lo)
        key = ("R" if form == "knee" else "RL") + (f":{w0}" if (form, w0) not in (("knee", int(_opt_w0)), ("log", 300)) else "")
        res[key] = dict(c=c, loo=lo, insample=ins, mean=ml, max=xl, rounds_mean=float(er.mean()), rounds_max=float(er.max()), n=len(B))
        print(f"  {form:5s} {w0:5d} | {c['t0']:6.0f} {c['c1']:6.2f} {c['c2']:6.2f} {c['cA']:6.1f} | {100 * mi:5.2f} % {100 * xi:5.2f} % | "
              f"{100 * er.mean():5.1f} % {100 * er.max():5.1f} % | {100 * ml:5.2f} % {100 * xl:5.2f} %")
    chosen = res["R"]["c"] if _opt_form == "knee" else res["RL"]["c"]
    # a schedule statistic in place of the mean nonzeros per PE (levels >= 1), on the builds with a schedule here
    Bs = [b for b, r in zip(B, rows) if "NR" in r]
    if len(Bs) >= 6:
        c, ins, er, lo = r_eval(Bs, "knee", int(_opt_w0))
        print(f"  on the {len(Bs)} builds with a schedule here: R alone: leave-one-genome-out {100 * summary(lo)[0]:.2f} % mean, {100 * summary(lo)[1]:.2f} % max; "
              f"rounds {100 * er.mean():.1f} % / {100 * er.max():.1f} %")
        for stat in ("pe_p99_rnd", "pe_max_rnd"):
            Bx = []
            for b, r in zip(B, rows):
                if "NR" not in r or len(r[stat]) != len(b["a"]):
                    continue
                a = np.array(r[stat], dtype=np.float64)
                a[0] = b["a"][0]
                Bx.append(dict(b, a=a))
            c, ins, er, lo = r_eval(Bx, "knee", int(_opt_w0))
            res["R+" + stat] = dict(c=c, loo=lo, insample=ins, mean=summary(lo)[0], max=summary(lo)[1], n=len(Bx))
            print(f"  R+{stat:11s} (n {len(Bx)}): cA {c['cA']:.1f} | totals in-sample {100 * summary(ins)[0]:.2f} % / {100 * summary(ins)[1]:.2f} % | rounds "
                  f"{100 * er.mean():.1f} % / {100 * er.max():.1f} % | leave-one-genome-out {100 * summary(lo)[0]:.2f} % mean, {100 * summary(lo)[1]:.2f} % max")
    # the v1 statistics model on the same systems (it models the v1 kernel: for the size of the gap only)
    try:
        sys.path.insert(0, os.path.abspath(f"{HERE}/../../.."))
        import predict_trsv as PT
        print("\nv1 statistics model (predict_trsv.predict_analytic: K, nnz, levels, leaves, S, CHUNK; no matrix)")
        seen = set()
        for r in rows:                                        # like for like: the v1 kernel's own runs, original graph
            g = r["genome"]
            if g in V1_CHIP and g not in seen and r.get("oK"):
                seen.add(g)
                chip, ch = V1_CHIP[g]
                t = PT.predict_analytic(int(r["oK"]), int(r["onnz"]), int(r["oL"]), int(r["S"]), n_leaves=400000, chunk=ch)["total"]
                res.setdefault("v1_own", {})[g] = dict(pred=t, chip=chip, err=t / chip - 1)
                print(f"  against the v1 kernel's own chip cycles: {g:6s} K {int(r['oK']):,} nnz {int(r['onnz']):,} L {int(r['oL'])} CHUNK {ch}: "
                      f"model {t:,.0f}, chip {chip:,} ({100 * (t / chip - 1):+.1f} %)")
        v1 = {r["name"]: PT.predict_analytic(int(r["K"]), int(r["nnz"]), int(r["L"]), int(r["S"]), n_leaves=400000)["total"] / r["y"] - 1 for r in rows}
        res["v1"] = dict(loo=v1, mean=summary(v1)[0], max=summary(v1)[1], n=len(v1))
        print(f"  CROSS-KERNEL (the v1 model on the reduced systems against the DLD kernel's cycles: the two kernels' gap, not a model error): "
              f"{100 * min(v1.values()):+.1f} ... {100 * max(v1.values()):+.1f} %")
    except Exception as e:                                    # noqa: BLE001
        print("v1 model not evaluated:", e)

    print("\nper build, leave-one-genome-out error (%):")
    ms = [m for m in ("S2", "S6", "S9", "O1", "R", "RL", "R+pe_p99_rnd", "F0", "lane", "v1") if m in res]
    print(f"{'name':18s} " + " ".join(f"{m[:7]:>7s}" for m in ms))
    for r in rows:
        print(f"{r['name']:18s} " + " ".join(f"{100 * res[m]['loo'][r['name']]:+7.2f}" if r["name"] in res[m]["loo"] else "      -" for m in ms))
    json.dump(dict(target=which, n=len(rows), model=chosen, t_end=t_end, models={k: {kk: vv for kk, vv in v.items()} for k, v in res.items()},
                   rows=[{k: r[k] for k in ("name", "genome", "prefix", "y", "rec", "new", "K", "nnz", "L", "KS", "ES", "oK", "onnz", "oL",
                                           "oblocks", "outputs")} for r in rows]), open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
