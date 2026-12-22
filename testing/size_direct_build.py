"""Convert a complete direct capacity scan to packed CSL compiler parameters."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--direction", required=True, choices=("gv", "gtw"))
    p.add_argument("--x-bands", required=True, type=int)
    p.add_argument("--channels", type=int, default=16)
    a = p.parse_args()
    report = json.loads(a.scan.read_text())
    capacity = report[a.direction]
    if not report["complete"] or "compile_blocker" in capacity:
        p.error("require a complete scan with a feasible capacity in this direction")
    w, h = report["grid_WH"]
    if not (1 <= a.x_bands <= w and 1 <= a.channels <= min(16, h)):
        p.error("incorrect input bands or hardware channels")
    m, n = report["tile_shape"]
    if a.direction == "gtw":
        m, n = n, m
    params = dict(W=w, H=h, num_rows=m, num_cols=n, max_nnz=capacity["max_nnz_per_PE"],
                  max_words=capacity["max_words"], row_bits=capacity["row_bits"],
                  x_bands=a.x_bands, rows_per_PE=capacity["rows_per_PE"],
                  cols_per_PE=capacity["cols_per_PE"], MEMCPYH2D_DATA_1_ID=2,
                  MEMCPYH2D_DATA_2_ID=3, MEMCPYD2H_DATA_1_ID=4)
    if params["max_nnz"] > 32767:
        p.error("max_nnz cannot fit in the CSL parameter")
    dims = "762,1172"
    plist = ",".join(f"{k}:{v}" for k, v in params.items())
    cmd = (f"--arch=wse3 --fabric-dims={dims} --fabric-offsets=4,1 "
           f"--params={plist} --memcpy --channels {a.channels} -o out")
    meta = dict(artifact_path=None, name="out", fabric_dims=dims, local_hw=True,
                sim=False, local=False, cslc_args=cmd, params=params, channels=a.channels)
    with a.out.open("x") as f:
        json.dump(meta, f, indent=2)
    print(cmd)


if __name__ == "__main__":
    main()
