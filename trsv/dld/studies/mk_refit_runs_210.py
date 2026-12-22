"""mk_refit_runs_210.py: builds model_refit_runs_210.json = SDK 2.10 square host-start CS-3 runs (lf_app4 + hw_best squares)."""
import json, os, re, glob, ast
D, W, L = os.environ["DATA"], os.environ["WORK"], os.environ["LOGS"]
def total(log):
    t = None
    for line in open(log, errors="replace"):
        m = re.search(r"cycles_max=(\d+)", line)
        if m and line.startswith("RESULT,") and "PASS" in line:
            t = int(m.group(1))
    return t
mats, runs = {}, []
def mkey(A):
    k = os.path.basename(A).replace("_A.npz", "")
    mats[k] = [A, A.replace("_A.npz", "_cutoffs.npy")]
    return k
lf = json.load(open(W + "/superpe_cur/out/lf_app4.json"))
for r in lf["runs"]:
    if r["layout"] != "square:755" or list(r["stagger"]) == [0.0, 0.0] or r.get("trim"):
        continue
    A = os.path.expandvars(r["A"].replace("$DATA", D))
    log = os.path.expandvars(r["log"].replace("$LOGS", L))
    spec = os.path.expandvars(r["spec"].replace("$SCHED", W + "/superpe_hw/sched_new"))
    hw = total(log)
    if hw is None:
        print("NO TOTAL", log); continue
    runs.append(dict(name=r["name"].replace(", appliance", ""), matrix=mkey(A), S=755, spec=spec,
                     chunk=int(r.get("chunk") or 1024), hw=hw, set=r.get("set", "test"), log=log, src="lf_app4"))
FIT_BEST = {"chr21", "chr1f128", "chr2f128", "chr10"}
for d in sorted(glob.glob(W + "/superpe_cur/hw_best/dld_S755_*best_sq")):
    name = os.path.basename(d).replace("dld_S755_", "").replace("best_sq", "")
    meta = json.load(open(d + "/artifact_path.json"))
    mat = meta["matrix"]; mat = ast.literal_eval(mat) if isinstance(mat, str) else mat
    logs = sorted(glob.glob(L + f"/offq_dld_S755_{name}best_sq_2*.log"))
    hw = None
    for lg in reversed(logs):
        hw = total(lg)
        if hw:
            break
    if hw is None:
        print("NO TOTAL", name); continue
    runs.append(dict(name=f"{name} best square", matrix=mkey(mat["file"]), S=755, spec="file:" + d + "/schedule.npz",
                     chunk=int(meta["chunk"]), hw=hw, set="fit" if name in FIT_BEST else "test", log=lg, src="hw_best"))
for k, (A, c) in mats.items():
    assert os.path.exists(A) and os.path.exists(c), (A, c)
P = lambda o: json.loads(json.dumps(o).replace(D, "$DATA").replace(W, "$WORK").replace(L, "$LOGS"))
mats, runs = P(mats), P(runs)
json.dump(dict(note="SDK 2.10 (appliance cbcore 2.10.0) square host-launched CS-3 runs, 2026-11-26/27; hw = last "
               "PASS RESULT cycles_max of the log", matrices=mats, runs=runs), open("model_refit_runs_210.json", "w"), indent=1)
for r in runs:
    print(f"{r['set']:4s} {r['name']:34s} {r['matrix']:18s} chunk {r['chunk']:5d} hw {r['hw']:8,d}")
print(len(runs), "runs", len(mats), "matrices")
