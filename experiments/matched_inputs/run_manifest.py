#!/usr/bin/env python3
"""run_manifest.py <spec file> [--out dir] [--only regex]: one JSON manifest per CS-3 run that is compared against a
GPU or CPU run (record every input and setting of such runs so the other side can repeat them;
manifests ONLY for runs with a GPU / CPU counterpart). Runs on the usernode next to the job dirs and logs
($WORK/final); the files are then copied into the repo, experiments/matched_inputs/runs/.

Spec, one run per line:  kind|graph|set dir|job|what it is compared against
  kind   pca      Lanczos / power PCA job of pca_jobs_d.sh (matched start: --lanczos-seed)
         solve    a triangular solve job of a GRG (UP or DOWN), hw_io.sh
         general  a general-factor solve job (studies/general)
  graph  key of experiments/matched_inputs/manifest.json `graphs` or of runs/graphs_extra.json (its GRG, carrier,
         weight and start digests are copied in), or - (no GRG behind the matrix)
  set    dir under $WORK/final holding hw/dld_S755_<job>, results.txt (or launch/results.txt), run_<job>.out
  "#tree <set or *> <tree dir>" lines name the driver tree a set launches from.
A manifest holds: the comparison, the code (driver tree stamp; md5 of each driver file and whether it equals main's
copy; kernel tree of the build), the build (artifact, cslc parameters, plan, matrix / cutoffs / schedule / weights
files with SHA-256), the exact driver command line, the right-hand side rule and seed (solves) or the start vector
and its digest (PCA), the solver settings, the allocation (job id, wafer, worker, times), software versions, and
one record per timed run / trial. PCA manifests also carry `section5_records`: per Lanczos run, the fields the
README's section 5 asks from the GPU / CPU side (graph, GRG digest, carriers digest, start digest, precision,
steps, components meeting 1e-6, max residual, seconds, device, software versions); all of them together go to
<out>/wafer_runs.jsonl. A job that has not run yet gets status "queued" with what is known before the run (inputs,
settings, the launch line); run the tool again after it ends. Host only: reads logs and files, launches nothing.
"""
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

F = os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "final")
HOME = os.path.expanduser("~")
LOGS = os.environ.get("LOGS", os.path.expanduser("~/kakuro/logs"))
CACHE = os.path.join(F, "manifests", ".sha_cache.json")
MAIN_MD5 = os.path.join(F, "manifests", "main_md5.txt")       # "<file> <md5>" of trsv/dld on origin/main (first line: #commit <id>)

GEN_NOTE = ("GPU / CPU side (studies/general/base_pm.py, cpu.py): the factor in its original order (<name>_L.npz of prep.py), "
            "b = numpy default_rng(3), f64 and f32, median of --reps solves after one warm-up, vectors on the device. "
            "Wafer side: the same factor as the level-ordered, diagonally prescaled system <prefix>_A.npz (prep.py; rows, "
            "nonzeros and levels in `factor.stats`), b = the driver's vector of `right_hand_side.log_line` (another seed "
            "and distribution than base_pm.py's). A direct triangular solve does the same operations for any b, so the two "
            "sides time the same work on different vectors: matched in the matrix, not in b.")


def rel(p):
    return p.replace(HOME, "~") if isinstance(p, str) else p


def sha256(path):
    """SHA-256 of a file (cached by path, size, mtime)."""
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    key = f"{os.path.realpath(path)}|{st.st_size}|{int(st.st_mtime)}"
    try:
        c = json.load(open(CACHE))
    except Exception:
        c = {}
    if key not in c:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        c[key] = h.hexdigest()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(c, open(CACHE, "w"))
    return c[key]


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def fileinfo(path):
    if not path or not isinstance(path, str):
        return None
    return {"path": rel(path), "bytes": os.path.getsize(path) if os.path.isfile(path) else None, "sha256": sha256(path)}


def kv(line):
    line = re.sub(r"\s+\(.*$", "", line.strip())
    d = {}
    for p in line.split(","):
        if "=" in p:
            k, v = p.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def num(d, skip=()):
    o = {}
    for k, v in d.items():
        if k in skip:
            continue
        try:
            x = float(v)
            o[k] = None if x != x else (int(v) if re.fullmatch(r"-?\d+", v) else x)     # nan -> null (not computed)
        except ValueError:
            o[k] = v
    return o


def last_block(setdir, job):
    """the last '== <job> (result)' block of the set's results file(s): file, header, lines."""
    for rf in (os.path.join(setdir, "results.txt"), os.path.join(setdir, "launch", "results.txt"), os.path.join(setdir, "results_op.txt")):
        if not os.path.exists(rf):
            continue
        head, cur, out = None, None, None
        for ln in open(rf, errors="replace"):
            if re.match(r"^== \S+ \(", ln):
                cur = None
                m = re.match(r"^== (\S+) \(result\)(.*)$", ln)
                if m and m.group(1) == job:
                    head, cur = ln.strip(), []
                    out = cur
                continue
            if cur is not None:
                cur.append(ln.strip())
        if out is not None:
            return rf, head, out
    return None, None, None


def find_log(setdir, job, head, kind):
    m = re.search(r"(\S+\.log)\s*$", head or "")
    if m and os.path.exists(m.group(1)):
        return m.group(1)
    for o in (os.path.join(setdir, f"run_{job}.out"), os.path.join(setdir, "launch", f"run_{job}.out")):
        if os.path.exists(o):
            g = re.findall(r"-> (\S+\.log)", open(o, errors="replace").read())
            if g and os.path.exists(g[-1]):
                return g[-1]
    pat = "pca_dld_S755_%s_*.log" if kind == "pca" else "offq_dld_S755_%s_*.log"
    g = sorted(glob.glob(os.path.join(LOGS, pat % job)), key=os.path.getmtime)
    return g[-1] if g else None


def launch_line(setdir, job):
    """the set's own launch record of the job (jobs.log of pca_jobs_d.sh, t10.log of t10_launch.sh / set_launch.sh)."""
    last = None
    for f in ("jobs.log", "t10.log", "cmp.log", "launch/jobs.log"):
        p = os.path.join(setdir, f)
        if os.path.exists(p):
            for ln in open(p, errors="replace"):
                if f" {job} launch (" in ln:
                    last = ln.strip()
    return last


def spec_source(setdir, job):
    """the source build dir named for the job in a launch spec (a set that launches copies of builds)."""
    cands = glob.glob(os.path.join(setdir, "*.spec")) + glob.glob(os.path.join(os.path.dirname(setdir), "*.spec")) + glob.glob(os.path.join(F, "t10", "*.spec"))
    src = None
    for sp in sorted(set(cands), key=os.path.getmtime):
        for ln in open(sp, errors="replace"):
            if ln.startswith(job + "|"):
                for fld in ln.strip().split("|")[1:4]:
                    fld = fld.replace("$HOME", HOME)
                    if "/dld_S755_" in fld and os.path.isdir(fld):
                        src = fld
    return src


def allocation(setdir, job, B):
    t = os.path.join(F, "alloc", "jobs.tsv")
    reldir = os.path.relpath(B, F)
    rows = []
    if os.path.exists(t):
        L = open(t).read().splitlines()
        hd = L[0].split("\t")
        for ln in L[1:]:
            r = dict(zip(hd, ln.split("\t")))
            if r.get("dir") == reldir:
                rows.append({k: r.get(k) for k in ("job", "phase", "wafer", "worker", "worker_GiB", "created", "started", "completed", "wait_s", "run_s")})
    sw = None
    rm = os.path.join(B, "run_meta.json")
    if os.path.exists(rm):
        try:
            ej = json.load(open(rm)).get("execute_jobs", [])
            done = [e for e in ej if e.get("software_versions")]
            if done:
                sw = done[-1]["software_versions"]
                if not rows:
                    rows = [{"job": done[-1].get("id"), "created": done[-1].get("start_time"), "started": done[-1].get("scheduled_time"),
                             "wafer": ",".join(done[-1].get("systems", []))}]
        except Exception:
            pass
    return rows, sw


def tree_of(B):
    for f in ("tree.ok", "build.ok"):
        p = os.path.join(B or "", f)
        if os.path.exists(p):
            m = re.search(r"^TREE=(.*)$", open(p).read(), re.M)
            if m:
                return m.group(1).strip()
    return None


def one(kind, graph, setrel, job, versus, man, trees, main_md5):
    setdir = os.path.join(F, setrel)
    B = os.path.join(setdir, "hw", "dld_S755_" + job)
    out = {"manifest": "experiments/matched_inputs/manifest.json version " + str(man.get("version")), "kind": kind, "job": job,
           "set": "$WORK/final/" + setrel, "compared_against": versus, "written": time.strftime("%FT%TZ", time.gmtime())}
    rf, head, blk = last_block(setdir, job)
    done = blk is not None
    log = find_log(setdir, job, head, kind) if done else None
    out["status"] = "done" if done else ("queued" if os.path.isdir(B) else "not launched")
    L = open(log, errors="replace").read().splitlines() if log else []
    lines = L if L else (blk or [])
    src = spec_source(setdir, job)
    # build
    ap = os.path.join(B, "artifact_path.json")
    a = json.load(open(ap)) if os.path.exists(ap) else {}
    mc, pc = a.get("matrix", {}), a.get("plan", {})
    if a:
        tar = glob.glob(os.path.join(B, "cs_*.tar.gz"))
        out["build"] = {
            "dir": rel(B), "source_build": rel(src) if src and os.path.realpath(src) != os.path.realpath(B) else None,
            "artifact": os.path.basename(tar[0]) if tar else None, "cslc_version": a.get("cslc_version"), "cslc_args": a.get("cslc_args"),
            "S": a.get("S"), "K_rows": a.get("K"), "nnz": a.get("nnz"), "rounds": a.get("rounds"), "channels": a.get("channels"),
            "plan": {k: pc.get(k) for k in ("chunk", "classes", "rounds", "schedule", "schedule_md5", "x_homes", "y_homes", "y_order", "mirror", "valp", "rp16", "pt16", "packnz", "nb", "same_homes") if k in pc},
            "matrix": {k: mc.get(k) for k in ("levels", "down", "fused", "seed", "val_seed", "general") if k in mc},
            "files": {"A": fileinfo(mc.get("file")), "cutoffs": fileinfo(mc.get("cutoffs")), "outputs": fileinfo(mc.get("outputs")),
                      "schedule": fileinfo(os.path.join(B, "schedule.npz")) if os.path.exists(os.path.join(B, "schedule.npz")) else None,
                      "weights_at_build": fileinfo(mc.get("fused_scale"))},
        }
    # how a solve starts on the wafer (a compile parameter of the build)
    if a:
        ca = a.get("cslc_args") or ""
        gs, al, ax = (re.search(p, ca) for p in (r"GOSTART:(\d+)", r"ALIGN:(\d+)", r"ALIGNX:(\d+)"))
        out["solve_start"] = {
            "mode": "wafer: go wavelet (--go-start)" if gs else "host: each PE starts at its own launch, aligned wait (--align)",
            "gostart_cycles": int(gs.group(1)) if gs else 0, "ALIGN": int(al.group(1)) if al else None, "ALIGNX": int(ax.group(1)) if ax else None,
            "note": (("kernel cycles are each PE's end stamp minus its start stamp (driver: t_end - t_start), so the wait for the wavelet is not "
                      "in them. The source PE sends it GOSTART = %d cycles after its own launch (%.3f ms at 750 MHz); that wait lies between the "
                      "launch and the read, so it is inside every end-to-end time (by the driver's timeline; the run's GO_START line gives how long "
                      "before the wavelet each PE was armed)") % (int(gs.group(1)), int(gs.group(1)) / 750e6 * 1e3) if gs else
                     "kernel cycles are each PE's end stamp minus its start stamp, after its aligned wait")}
    # code
    tname = trees.get(setrel, trees.get("*"))
    if kind != "pca" and setrel not in trees and any(x.startswith("RESULT_SOLVE_TRIAL,") for x in lines):
        tname = "tree_sq_t"                               # only that tree's solve driver prints trial lines
    tdir = os.path.join(F, tname, "trsv", "dld") if tname else None
    kt, kts = tree_of(B) or tree_of(src), "TREE= stamp of the build dir (tree.ok / build.ok)"
    if not kt and "/hwpf/" in (src or B):
        c = os.path.join(F, "tree_final", "COMMIT")
        kt = open(c).read().strip() if os.path.exists(c) else None
        kts = "no stamp in the build dir: hwpf builds are made by pbatchF.sh from tree_final (its COMMIT file)"
    fz = {}
    if os.path.exists(os.path.join(F, "freeze.ok")):
        fz = dict(p.split("=", 1) for p in open(os.path.join(F, "freeze.ok")).read().split() if re.match(r"^(kernel_square|kernel_pca)=", p))
    want = fz.get("kernel_pca" if kind == "pca" else "kernel_square")
    code = {"kernel_tree_of_build": kt, "kernel_tree_source": kts if kt else None, "frozen_kernel": want,
            "build_is_frozen_kernel": (kt == want) if (kt and want) else None, "main_commit_compared": main_md5.get("#commit")}
    if tdir and os.path.isdir(tdir):
        stamp = os.path.join(F, tname, "COMMIT")
        code["driver_tree"] = tname
        code["driver_tree_stamp"] = open(stamp).read().strip() if os.path.exists(stamp) else None
        fl = (["run_pca.py", "dld_pca.py"] if kind == "pca" else ["run_dld_test.py"]) + ["dld_io.py", "dld_plan.py", "dld_matrix.py", "launch_dld.py", "io_native.c"]
        code["driver_files"] = {f: {"md5": md5(os.path.join(tdir, f)), "equals_main": (md5(os.path.join(tdir, f)) == main_md5[f]) if f in main_md5 else None}
                                for f in fl if os.path.exists(os.path.join(tdir, f))}
    code["driver_vs_main"] = (
        "The launch trees are the frozen kernels' trees (eb31605 square, 382af16 PCA / Lanczos) plus the driver patches named in the stamp. "
        "Files marked equals_main false differ from main (the commit in main_commit_compared) in two kinds of "
        "code. (1) Code these builds do not run or that only prints: dld_plan.py: main adds the opt-in MAP2 tables (--map2) and the level / "
        "levelcyc class maps; run_dld_test.py: main adds the MAP2 table check and the OUT_SHA1 line (a hash of the first solve's output); "
        "launch_dld.py (solve tree): main reports a missing PCA download instead of raising. (2) The host thread count (main and "
        "tree_sq_t2; dld_io.py, run_dld_test.py): the count of the host pack / unpack loops is timed on the pack when the pack is the larger "
        "host vector (a DOWN solve) and the job prints IO_THREADS; a tree before that (tree_eb31605, tree_sq_t, the PCA trees) times the output "
        "gather. That changes host pack / unpack / complete times of a DOWN job only (host_pack.threads and host_pack.timed_on of this manifest "
        "say what the job ran with), never the kernel, the plan, the data on the link or a checked value. The driver rebuilds the plan and "
        "asserts the build's compile-time parameters, so a plan that differed would stop the job.")
    out["code"] = code
    # the graph's digests
    g = man.get("graphs", {}).get(graph) if graph != "-" else None
    if g:
        d = g.get("grg_digests", {})
        out["graph"] = {"key": graph, "grg": g.get("grg"), "source": g.get("source"), "grg_bytes": d.get("bytes"), "grg_sha256": d.get("file_sha256"), "samples": d.get("samples"),
                        "mutations": d.get("mutations"), "nodes": d.get("nodes"), "carriers_sha256": d.get("carriers_sha256"),
                        "std_weights_sha256": d.get("std_weights_sha256"), "std_weights_fsum": d.get("std_weights_fsum")}
    cmd = next((ln.split(":", 1)[1].strip() for ln in L if ln.startswith("run command:")), None)
    out["command"] = cmd
    out["launch_record"] = launch_line(setdir, job)
    args_known = cmd or out["launch_record"] or ""
    out["log"] = rel(log)
    # the host side of this job: native loops or numpy, the thread count and the loop it was timed on. The solve
    # driver timed the output gather until tree_sq_t2, which times the pack when the pack is the larger
    # host vector (a DOWN solve): before that a build with few outputs drew its count by chance (1000 Genomes DOWN:
    # 4, 8 or 16), so pack / complete times of such a job are not comparable with another job's.
    hp = next((ln.strip() for ln in L if "host pack / unpack:" in ln or "host gather:" in ln), None)
    cal = next((ln.strip() for ln in L if "ms by threads" in ln), None)
    iot = num(kv(next((ln for ln in L if ln.startswith("IO_THREADS,")), "")))
    mt = re.search(r"-> (\d+) thread", cal or "")
    if hp or cal or iot:
        out["host_pack"] = {
            "path_line": hp, "native": (("io_native.so" in hp) and "numpy" not in hp) if hp else None, "calibration_line": cal,
            "threads": iot.get("threads", int(mt.group(1)) if mt else None),
            "timed_on": iot.get("timed_on", ("pack" if (cal or "").startswith("host pack of") else "unpack (output gather)") if cal else None),
            "io_threads_line": iot or None}
    out["settings_line"] = next((ln.strip() for ln in L if ln.strip().startswith("settings:")), None)
    mem = next((ln for ln in L if "worker memory request" in ln), None)
    out["worker_memory_request"] = mem.split(":", 1)[1].strip() if mem else None
    out["allocation"], cluster_sw = allocation(setdir, job, B)
    out["software"] = dict(man.get("_software") or {}, cluster=cluster_sw)
    wafer = (out["allocation"][-1].get("wafer") if out["allocation"] else None) or "?"
    if kind == "pca":
        w = {"weighting": "std (as built)" if "--weights" not in args_known else "file given to the driver"}
        if g:
            w.update({"wafer_std_file": g.get("std_file"), "wafer_std_file_sha256_expected": g.get("std_file_sha256"), "wafer_std_file_fsum": g.get("std_file_fsum")})
            wb = (out.get("build", {}).get("files", {}) or {}).get("weights_at_build")
            if wb:
                w["weights_at_build_match"] = wb.get("sha256") == g.get("std_file_sha256")
        out["weights"] = w
        st = [kv(ln) for ln in lines if ln.startswith("LANCZOS_START,")]
        exp = g.get("start_sha256") if g else None
        sm = re.search(r"--lanczos-seed (\d+)", args_known)
        out["start"] = {"generator": man.get("start", {}).get("generator"), "seed_requested": int(sm.group(1)) if sm else None,
                        "sha256_expected": exp, "sha256_logged": sorted({s.get("sha256") for s in st}) or None,
                        "match": (bool(st) and all(s.get("sha256") == exp for s in st)) if (done and exp) else None,
                        "note": None if st or not done else "no LANCZOS_START line: the Lanczos starts of this job are draws of the driver's stream (not a matched run)"}
        out["solver"] = man.get("lanczos")
        out["clock"] = man.get("timing", {}).get("wafer")
        runs = {}
        for ln in lines:
            for pre, tag in (("RESULT_LANCZOS,", "result"), ("LANCZOS_CONV,", "conv"), ("LANCZOS_PARTS,", "parts"), ("LANCZOS_WAFER,", "wafer_cycles")):
                if ln.startswith(pre):
                    d = kv(ln)
                    r = runs.setdefault(d.get("run"), {"run": d.get("run")})
                    r[tag] = num(d, ("run",))
                    if pre == "RESULT_LANCZOS,":
                        r["check"] = "PASS" if ln.rstrip().endswith("PASS") else "FAIL"
        order = sorted(runs, key=lambda s: int(re.sub(r"\D", "", s.split(":")[0]) or 0))
        out["lanczos_runs"] = [runs[k] for k in order]
        by_run = {s.get("run"): s for s in st}
        recs = []
        for i, k in enumerate(order):
            r, s = runs[k], by_run.get(k) or (st[i] if i < len(st) else {})
            res, conv = r.get("result", {}), r.get("conv", {})
            recs.append({"graph": graph, "grg_sha256": out.get("graph", {}).get("grg_sha256"), "carriers_sha256": out.get("graph", {}).get("carriers_sha256"),
                         "start_sha256": s.get("sha256"), "start_seed": s.get("seed"), "weights": "std",
                         "precision": (man.get("lanczos", {}).get("precision") or "").replace("wafer: ", ""),
                         "steps": res.get("steps"), "components_meeting_1e-6": conv.get("est_le_1e-6"), "of_components": conv.get("components"),
                         "max_estimate": res.get("est_max"), "max_residual_f64": res.get("max_resid"),
                         "max_residual_note": None if res.get("max_resid") is not None else "float64 residual computed for the job's last run only (--resid-runs last)",
                         "seconds": res.get("pca_s"), "seconds_lanczos": res.get("lanczos_s"), "seconds_ritz": res.get("ritz_s"),
                         "reference_check": r.get("check"), "device": f"Cerebras CS-3 (WSE-3), {wafer}", "job": job,
                         "wsjob": out["allocation"][-1].get("job") if out["allocation"] else None, "run": k, "run_index": i,
                         "software": out["software"]})
        out["section5_records"] = recs
        pw = [ln for ln in lines if ln.startswith("RESULT_PCA,")]
        out["power_runs"] = {"n": len(pw), "note": "power-iteration starts are draws of the driver's stream (--seed); not matched runs",
                             "pca_s": [num(kv(ln)).get("pca_s") for ln in pw], "steps": [num(kv(ln)).get("steps") for ln in pw]}
        once = {}
        for ln in lines:
            if ln.startswith("PCA_LOAD,") or ln.startswith("PCA_TABLES,"):
                once.update(num(kv(ln)))
        out["once_per_job"] = once
        out["result"] = next((ln for ln in lines if ln.startswith("RESULT_PCA_ALL,")), None)
    elif kind == "query":
        qd = os.path.join(F, "cmp", "qin")
        arch = json.load(open(os.path.join(qd, "arch.json"))).get(job, {}) if os.path.exists(os.path.join(qd, "arch.json")) else {}
        qi = os.path.join(qd, "%s_query_inputs.json" % arch.get("graph", graph))
        inp = json.load(open(qi)) if os.path.exists(qi) else {}
        d = inp.get("down" if arch.get("direction") == "down" else "up", {})
        lay = next((json.loads(ln.split(" ", 1)[1]) for ln in L if ln.startswith("QUERY_LAYOUT ")), None)
        out["query"] = {
            "what": "one complete product in the GRG's own orders per repetition: pack the input vector into the device layout, H2D, launch, "
                    "D2H, gather into output order (down_query.py; total = haplotype_to_mutation_ms / mutation_to_haplotype_ms)",
            "direction": arch.get("direction"), "order": inp.get("order"), "vectors": arch.get("shapes", {}).get("vectors"),
            "generator": arch.get("generator"), "vectors_int8_sha256": arch.get("vectors_int8_sha256"),
            "vectors_float32_sha256": arch.get("vectors_float32_sha256"), "expected_float64_sha256": arch.get("expected_float64_sha256"),
            "reference": inp.get("reference"), "reference_checks": inp.get("checks"), "expected_max_abs": d.get("expected_max_abs"),
            "tolerance": "0 (--query-atol 0 --query-rtol 0): every product of every repetition equals the float64 reference",
            "grg": arch.get("grg"), "grg_sha256_of_inputs": arch.get("grg_sha256"),
            "grg_matches_manifest": (arch.get("grg_sha256") == (out.get("graph") or {}).get("grg_sha256")) if arch.get("grg_sha256") and out.get("graph") else None,
            "inputs_software": inp.get("software"), "inputs_tool": "experiments/matched_inputs/query_inputs.py <grg> <tag> <dir>",
            "archive": {k: arch.get(k) for k in ("archive", "archive_bytes", "archive_sha256", "map", "map_sha256", "rows", "mutations", "mutations_without_row", "samples", "checks")},
            "layout_line": lay,
            "digests_logged_match": ((lay.get("vectors_sha256") == arch.get("vectors_float32_sha256")) and (lay.get("expected_sha256") == arch.get("expected_float64_sha256"))) if lay else None}
        out["precision"] = "f32 on the wafer; inputs are -1, 0, 1, so every product is an integer below 2^24 and exact in f32"
        out["go_start_line"] = None                        # query mode reads no time stamps
        out["query_first"] = next((ln for ln in lines if ln.startswith("QUERY_FIRST,")), None)
        out["query_reps"] = [json.loads(ln.split(" ", 1)[1]) for ln in L if ln.startswith("QUERY_REP ")] or None
        out["query_results"] = [num(kv(ln)) for ln in lines if re.match(r"^RESULT_(UP|DOWN)_QUERY,", ln)] or None
        out["result"] = next((ln for ln in lines if re.match(r"^RESULT_(UP|DOWN)_QUERY,", ln)), None)
    else:
        out["go_start_line"] = next((ln.strip() for ln in lines if ln.startswith("GO_START,")), None)
        rl = next((ln.strip() for ln in L if ln.strip().startswith("rhs:")), None)
        out["right_hand_side"] = {
            "log_line": rl,
            "rule": "run_dld_test.py: rng = numpy.random.default_rng(x_seed), x_seed = --x-seed or the build's matrix seed + 1; b = rng.random(K) "
                    "(float64, then for a valued system a random sign from the same stream); b kept only on the system's b rows; b~ = b / diag(L); "
                    "sent as float32. With --rhs <file> the vectors of grg_rhs.py instead.",
            "x_seed": (lambda m: int(m.group(1)) if m else None)(re.search(r"seed (\d+)", rl or "")),
            "matrix_seed": mc.get("seed")}
        out["precision"] = "f32 on the wafer; outputs checked against a float64 reference on the host (--rtol in `command`)"
        out["solve_sequences"] = [num(kv(ln)) for ln in lines if ln.startswith("RESULT_SOLVE,")]
        out["trials"] = [num(kv(ln)) for ln in lines if ln.startswith("RESULT_SOLVE_TRIAL,")] or None
        out["probe"] = [ln for ln in lines if ln.startswith("PROBE,solve,")] or None
        out["probe_trials"] = [ln for ln in lines if ln.startswith("PROBE,trial,")] or None
        out["kernel_cycles_lines"] = [ln.strip() for ln in lines if "on-chip solve (TSC max, cycles)" in ln] or None
        out["verify_line"] = next((ln.strip() for ln in lines if ln.strip().startswith("verify:")), None)
        out["result"] = next((ln for ln in lines if ln.startswith("RESULT,")), None)
        if kind == "general":
            base = re.sub(r"_A\.npz$", "", mc.get("file") or "")
            sj = base + "_stats.json"
            stats = json.load(open(sj)) if os.path.exists(sj) else {}
            name = stats.get("name") or os.path.basename(base)
            out["factor"] = {"name": name, "kind": stats.get("kind"),
                             "prep_command": f"python3 trsv/dld/studies/general/prep.py '{name}'   (SuiteSparse matrix via fetch_ss.sh; lap2d:<n> is generated)",
                             "stats": {k: stats.get(k) for k in ("rows", "nnz_L", "nnz_off", "levels", "nnz_A", "nnz_tril_A", "pattern_residual", "nonpositive_pivots")},
                             "stats_file": fileinfo(sj)}
            lf = man.get("_factor_files", {}).get(os.path.basename(base))
            if lf:
                wa = (out.get("build", {}).get("files", {}).get("A") or {}).get("sha256")
                out["factor"]["gpu_cpu_side_file"] = dict(lf, A_matches_wafer_build=(lf.get("A_sha256") == wa) if wa else None,
                                                          note="<name>_L.npz of the prep directory whose <name>_A.npz is byte-identical to this build's matrix file")
            out["comparison_inputs"] = GEN_NOTE
    return out


def main():
    a = sys.argv[1:]
    outdir, only, spec = os.path.join(F, "manifests"), re.compile("."), None
    while a:
        x = a.pop(0)
        if x == "--out":
            outdir = a.pop(0)
        elif x == "--only":
            only = re.compile(a.pop(0))
        else:
            spec = x
    man = json.load(open(os.path.join(F, "manifests", "manifest.json")))
    gx = os.path.join(F, "manifests", "graphs_extra.json")      # graphs manifest.json does not hold (mk_extra.py)
    if os.path.exists(gx):
        for k, v in json.load(open(gx)).get("graphs", {}).items():
            man.setdefault("graphs", {}).setdefault(k, v)
    ff = os.path.join(F, "manifests", "gen_factor_files.json")  # the general factors' L files (GPU / CPU side input)
    man["_factor_files"] = json.load(open(ff)).get("factors", {}) if os.path.exists(ff) else {}
    try:
        pv = subprocess.run([os.path.join(os.environ.get("SDK_VENV", os.path.join(HOME, "sdk_venv")), "bin/pip"), "list"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=60).stdout
        man["_software"] = {m.group(1): m.group(2) for m in re.finditer(r"^(cerebras-sdk|cerebras-appliance|numpy|scipy)\s+(\S+)", pv, re.M)}
        man["_software"]["note"] = "usernode client venv; the driver runs in the worker's cs_python (numpy 1.25.0, same start digest: README section 3)"
    except Exception:
        man["_software"] = None
    main_md5 = {}
    if os.path.exists(MAIN_MD5):
        for ln in open(MAIN_MD5):
            p = ln.split()
            if len(p) == 2:
                main_md5[p[0]] = p[1]
    trees, n, flat = {}, 0, []
    os.makedirs(outdir, exist_ok=True)
    for ln in open(spec):
        ln = ln.strip()
        if ln.startswith("#tree "):
            _, s, t = ln.split()
            trees[s] = t
            continue
        if not ln or ln.startswith("#"):
            continue
        kind, graph, setrel, job, versus = ln.split("|", 4)
        if not only.search(job):
            continue
        m = one(kind, graph, setrel, job, versus, man, trees, main_md5)
        fn = os.path.join(outdir, f"{setrel.replace('/', '_')}__{job}.json")
        json.dump(m, open(fn, "w"), indent=1)
        n += 1
        flat += m.get("section5_records", [])
        st = m.get("start", {})
        print(f"{setrel} {job}: {m['status']}" + (f", start match {st.get('match')}, {len(m.get('lanczos_runs', []))} Lanczos runs" if kind == "pca"
                                                 else f", {len(m.get('query_reps') or [])} query repetitions, digests match {m['query']['digests_logged_match']}" if kind == "query"
                                                 else f", {len(m.get('trials') or [])} trial lines, rhs seed {m['right_hand_side']['x_seed']}"))
    with open(os.path.join(outdir, "wafer_runs.jsonl"), "w") as f:
        for r in flat:
            f.write(json.dumps(r) + "\n")
    print(f"run_manifest: {n} manifest(s), {len(flat)} per-run record(s) in {outdir}")


if __name__ == "__main__":
    main()
