"""Verify one complete PCA request through a usernode download and FP64 reference comparison."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trsv"))
from product_output import file_digest


def audit(log, archive, reference):
    lines = log.read_text().splitlines()

    def record(tag):
        matching = [s for s in lines if s.startswith(tag + ",")]
        if len(matching) != 1:
            raise ValueError(f"expected one {tag} in a single-request benchmark, got {len(matching)}")
        return dict(f.split("=", 1) for f in matching[0].split(",")[1:] if "=" in f)

    stage, = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("DLD_STAGE_TIMING ")]
    overall, result, start = (record(tag) for tag in ("RESULT_PCA_ALL", "RESULT_LANCZOS", "LANCZOS_START"))
    verified, produced, downloaded = (record(tag) for tag in ("PCA_VERIFY", "PCA_OUTPUT", "PCA_DOWNLOAD"))
    if (overall["runs"] != "0" or overall["lanczos_runs"] != "1" or result["converged"] != "1"
            or not all(any(s.startswith(tag + ",") and s.endswith(",PASS") for s in lines)
                       for tag in ("RESULT_PCA_ALL", "RESULT_LANCZOS"))):
        raise ValueError("expected exactly one converged Lanczos solve and a passing result")
    if len({r["run"] for r in (result, start, verified, produced)}) != 1:
        raise ValueError("returned components do not belong to the timed solve")
    k = int(result["npc"])
    if int(verified["residual_checks"]) != k or verified["residual_backend"] != "fp64":
        raise ValueError("all returned components must pass independent FP64 residual checks")
    max_residual = float(result["max_resid"])
    if not 0 <= max_residual <= 1e-5:
        raise ValueError("largest independently measured residual exceeds the comparison threshold")
    if (file_digest(archive) != produced["sha256"] or produced["sha256"] != downloaded["sha256"]
            or int(produced["bytes"]) != int(downloaded["bytes"]) or int(downloaded["bytes"]) != archive.stat().st_size):
        raise ValueError("downloaded PCA file differs from the published result")
    with np.load(archive, allow_pickle=False) as q, np.load(reference, allow_pickle=False) as ref:
        if str(q["run"].item()) != result["run"]:
            raise ValueError("archived result tag differs from timed solve")
        ids, ref_ids = q["x_rows"], ref["x_rows"]
        v = q["vec"].astype(np.float64, copy=False)
        lam = q["lam"]
        if (v.shape != (int(result["samples"]), k) or ids.shape != (len(v),) or ids.shape != ref_ids.shape
                or lam.shape != (k,) or len(np.unique(ids)) != len(ids)):
            raise ValueError("unexpected delivered PCA dimensions")
        order = np.argsort(ref_ids)
        at = np.searchsorted(ref_ids[order], ids)
        if np.any(at >= len(ids)) or not np.array_equal(ref_ids[order[at]], ids):
            raise ValueError("sample IDs differ from the FP64 reference")
        expected = ref["vec"][order[at], :k]
        error = np.max(np.abs(lam / ref["lam"][:k] - 1))
        cosine = np.min(np.abs(np.einsum("ij,ij->j", v, expected)) /
                        (np.linalg.norm(v, axis=0) * np.linalg.norm(expected, axis=0)))
        gram = np.max(np.abs(v.T @ v - np.eye(k)))
        if not (error < 1e-5 and cosine > .999 and gram < 1e-4):
            raise ValueError(f"component comparison failed: eigenvalues {error}, cosine {cosine}, Gram error {gram}")
    ready = float(downloaded["session_ready_to_download_s"])
    request = float(downloaded["session_start_to_download_s"])
    if not (0 < ready <= request and abs(request - ready - stage["session_open_s"]) < 0.00001):
        raise ValueError("session timing boundaries do not match")
    return dict(samples=len(v), components=k, steps=int(result["steps"]), seed=int(start["seed"]),
                start_sha256=start["sha256"], file_sha256=produced["sha256"], bytes=archive.stat().st_size,
                max_lam_rel=float(error), min_abs_cos=float(cosine), max_gram_error=float(gram),
                max_residual=max_residual, estimated_residual=float(result["est_max"]),
                stopping_tol=float(result["tol"]), session_open_s=stage["session_open_s"],
                session_ready_to_download_s=ready, session_start_to_download_s=request,
                resident_s=float(result["pca_s"]), verify_s=float(verified["seconds"]))


def compare(before, after, reference):
    """Compare two verified single requests for one compiled operator and the same starting vector."""
    if before.resolve() == after.resolve():
        raise ValueError("provide distinct application runs")
    cfg_path = Path("artifact_path.json")
    if file_digest(before / cfg_path) != file_digest(after / cfg_path):
        raise ValueError("compiled configurations differ")
    cfg = json.loads((before / cfg_path).read_text())
    inputs = {"device": cfg["artifact_path"], "schedule": cfg["plan"].get("schedule")}
    inputs.update({k: cfg["matrix"].get(k) for k in ("file", "cutoffs", "outputs", "fused_scale")})
    hashes = {}
    for key, name in inputs.items():
        if not name:
            continue
        a, b = before / name, after / name
        digest = file_digest(a)
        if not a.samefile(b) and digest != file_digest(b):
            raise ValueError(f"different {key} files")
        hashes[key] = digest
    a, b = (audit(d / "worker.log", d / "pcs.npz", reference) for d in (before, after))
    for key in ("seed", "start_sha256", "samples", "components", "steps", "stopping_tol"):
        if a[key] != b[key]:
            raise ValueError(f"single-request workload mismatch in {key}")
    with np.load(before / "pcs.npz", allow_pickle=False) as x, np.load(after / "pcs.npz", allow_pickle=False) as y:
        if not np.array_equal(x["x_rows"], y["x_rows"]) or str(x["run"].item()) != str(y["run"].item()):
            raise ValueError("sample order or solver settings differ")
        identical = all(np.array_equal(x[k], y[k]) for k in ("lam", "vec"))
    return dict(inputs=hashes, exact_components=identical, baseline=a, candidate=b,
                download_change_s=b["session_ready_to_download_s"] - a["session_ready_to_download_s"],
                verify_change_s=b["verify_s"] - a["verify_s"])


if __name__ == "__main__" and sys.argv[1:2] == ["pair"]:
    parser = argparse.ArgumentParser(description=compare.__doc__)
    for key in ("baseline_dir", "candidate_dir", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args(sys.argv[2:])
    print("PCA_REQUEST_PAIR " + json.dumps(compare(args.baseline_dir, args.candidate_dir, args.reference)))
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("log", "archive", "reference"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print("PCA_SINGLE_REQUEST " + json.dumps(audit(args.log, args.archive, args.reference)))
