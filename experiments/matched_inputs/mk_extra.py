"""mk_extra.py <input dir> <runs dir>: side inputs of run_manifest.py made off the usernode:
  graphs_extra.json     graphs that manifest.json does not hold (1000 Genomes chr21: digests by matched_inputs.py grg
                        on the Perlmutter project file)
  gen_factor_files.json the general factors' <name>_L.npz (the GPU / CPU side's input, original order) with SHA-256,
                        from the prep directory whose <name>_A.npz has the SHA-256 of the wafer build's matrix file
"""
import glob
import hashlib
import json
import os
import sys

# <input dir>: kgp21/kgp_chr21.grg and gen/ (the general factors' prep directory); <runs dir>: the manifests
T, R = (os.path.join(p, "") for p in sys.argv[1:3])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


kg21 = {"kind": "grg", "file": "kgp_chr21.grg", "bytes": 77003895, "file_sha256": "eb2eb81cdbd93119f9543bc0ee14c0afec51be8273bcdc2a6546f43815c14797",
        "samples": 6404, "mutations": 1002752, "nodes": 2002216, "pygrgl": "2.12", "numpy": "2.0.0", "carriers_sum": 286008074, "carriers_zero": 0,
        "carriers_all": 0, "variable_mutations": 1002752, "carriers_sha256": "1deecea639cb586c041760c9117d541ddce8d6e55fd019ed87f4816e6e642f9e",
        "std_weights_sha256": "df5642a6016873b2e747f97f536985d49a7706e4b8e9f84d1fa1d6d2dca34c97", "std_weights_fsum": 685484201.6087732,
        "std_weights_max": 1601.5001562011873}
assert sha(T + "kgp21/kgp_chr21.grg") == kg21["file_sha256"]
extra = {"note": "Graphs of compared runs that experiments/matched_inputs/manifest.json does not hold; same fields as its `graphs` entries "
                 "(matched_inputs.py grg). Fold into manifest.json when that file is next edited.",
         "graphs": {"kgp_chr21": {
             "grg": "1kGP_high_coverage_Illumina.chr21.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg",
             "source": "Perlmutter project storage, folder grg/1000genome (the file of that folder; its chr1 file has the SHA-256 manifest.json gives for kgp_chr1)",
             "grg_digests": kg21}}}
json.dump(extra, open(R + "graphs_extra.json", "w"), indent=1)

# wafer-side A digests from the manifests already written
want = {}
for f in glob.glob(R + "gen__*.json"):
    m = json.load(open(f))
    a = m["build"]["files"]["A"]
    want[os.path.basename(a["path"])[: -len("_A.npz")]] = a["sha256"]
out = {"note": "The general factors' L files (prep.py; the input of base_pm.py / cpu.py on the GPU / CPU side), from the prep directory whose "
               "<name>_A.npz is byte-identical to the wafer build's matrix file (A_matches_wafer_build).", "factors": {}}
for key, wsha in sorted(want.items()):
    for d in (T + "gen/", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "gen/")):
        A, Lf = d + key + "_A.npz", d + key + "_L.npz"
        if os.path.exists(A) and os.path.exists(Lf):
            ok = sha(A) == wsha
            if ok or key not in out["factors"]:
                out["factors"][key] = {"L_file": key + "_L.npz", "L_bytes": os.path.getsize(Lf), "L_sha256": sha(Lf), "A_sha256": sha(A),
                                       "A_matches_wafer_build": ok,
                                       "extra_files": {s: sha(d + key + s) for s in ("_d.npy", "_perm.npy", "_cutoffs.npy") if os.path.exists(d + key + s)}}
            if ok:
                break
json.dump(out, open(R + "gen_factor_files.json", "w"), indent=1)
for k, v in out["factors"].items():
    print(k, v["A_matches_wafer_build"], v["L_bytes"], v["L_sha256"][:12])
print("missing:", sorted(set(want) - set(out["factors"])))
