#!/usr/bin/env python3
"""
test_pca_driver_host.py — run_pca.py end to end on the host, no SDK: fused_gate.py --same-homes and compile_dld.py
--pca with a stand-in cslc (it writes out/out.json from --params), then run_pca.py against a stand-in runtime that
does what the kernel's PCA entry points do, in numpy: the solve is the float64 operator rounded to float32 (the
kernel's solve is checked bit for bit by test_pca_host.py and on the simulator), the step is dld_pca.emulate_step
(the kernel's float32 order of the all-reduce and the projection). Checks that the driver's transfers, launches and
gates hold together (RESULT_PCA lines PASS) before a wafer job is spent on it.

  python3 test_pca_driver_host.py
"""
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

FAKE_CSLC = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
params = next(x for x in a if x.startswith("--params=")).split("=", 1)[1]
name = a[a.index("-o") + 1]
os.makedirs(name, exist_ok=True)
p = dict(kv.split(":") for kv in params.split(","))
json.dump({"params": {k: int(v) for k, v in p.items()}}, open(os.path.join(name, "out.json"), "w"))
'''

FAKE_RT = r'''
"""Stand-in for cerebras.sdk.runtime.sdkruntimepybind: the kernel's PCA entry points in numpy (test only)."""
import enum, os, sys
import numpy as np
f32 = np.float32


class MemcpyDataType(enum.Enum):
    MEMCPY_32BIT = 0
    MEMCPY_16BIT = 1


class MemcpyOrder(enum.Enum):
    ROW_MAJOR = 0
    COL_MAJOR = 1


class SdkRuntime:
    def __init__(self, name, cmaddr=None, **kw):
        self.d = None

    def load(self):
        pass

    def run(self):
        pass

    def stop(self):
        pass

    def get_id(self, name):
        return name

    def _setup(self):
        if self.d is None:
            g = sys.modules["__main__"].__dict__
            pl, S = g["pl"], g["S"]
            self.g, self.pl, self.S, self.n = g, pl, S, pl.n_pes
            self.d = dict(x_local=np.zeros((pl.MAX_X, self.n), f32), y_local=np.zeros((pl.MAX_Y, self.n), f32),
                          pca_hist=np.zeros((256, self.n), f32), pca_cyc=np.zeros((4, self.n), np.uint32),
                          time_buf=np.zeros((6, self.n), np.uint32), pca_cfg=np.zeros((2, self.n), f32))
            ch = int(g["cparams"]["CHUNK"])
            self.LZ_L = -(-ch // S)
            self.d["lz_in"] = np.zeros((self.LZ_L, self.n), f32)
            self.d["lz_out"] = np.zeros((8 * pl.MAX_Y, self.n), f32)
            self.pcs = np.zeros((int(g["NPC"]), pl.MAX_Y, self.n), f32)
            import dld_pca
            self.dp = dld_pca
            self.own = dld_pca.own_words(pl)

    def _idx(self, x0, y0, w, h, L, order):
        X, Y, Wd = np.meshgrid(np.arange(w), np.arange(h), np.arange(L), indexing="ij")
        pe = (x0 + X) * self.S + (y0 + Y)
        if order == MemcpyOrder.ROW_MAJOR:
            flat = (Y * w + X) * L + Wd
        else:
            flat = (Wd * w + X) * h + Y
        return flat.ravel(), Wd.ravel(), pe.ravel()

    def memcpy_h2d(self, sym, arr, x0, y0, w, h, L, streaming=False, data_type=None, order=None, nonblock=False):
        self._setup()
        if sym not in self.d:
            return 0                                   # the solve's tables: the stand-in solve does not read them
        flat, wd, pe = self._idx(x0, y0, w, h, L, order)
        self.d[sym][wd, pe] = np.asarray(arr).view(self.d[sym].dtype)[flat]
        return 0

    def memcpy_d2h(self, out, sym, x0, y0, w, h, L, streaming=False, data_type=None, order=None, nonblock=False):
        self._setup()
        flat, wd, pe = self._idx(x0, y0, w, h, L, order)
        out.view(self.d[sym].dtype)[flat] = self.d[sym][wd, pe]
        if sym == "lz_out" and os.environ.get("TEST_INVALID_RITZ"):
            if os.environ["TEST_INVALID_RITZ"] == "scale":
                out.view(np.float32)[:] *= 2
            else:
                out.fill(np.nan)
        return 0

    def task_wait(self, h):
        pass

    def _solve(self):
        g, pl = self.g, self.pl
        xr = g["xr"]
        xw = self.d["x_local"]
        xin = xw[np.asarray(pl.x_idx)[xr], np.asarray(pl.x_pe)[xr]].astype(np.float64)
        y = g["op"](xin).astype(f32)
        yw = np.zeros_like(self.d["y_local"])
        yw[np.asarray(pl.x_idx)[xr], np.asarray(pl.x_pe)[xr]] = y        # same homes: output word = input word
        self.d["y_local"] = yw

    def _step(self, nf, k, src_x):
        x, hist, _g = self.dp.emulate_step(self.S, self.pl.G, self.own, self.d["x_local"], self.d["y_local"],
                                           self.pcs, nf, self.d["pca_cfg"][0, 0], src_x=src_x)
        self.d["x_local"] = x
        self.d["pca_hist"][4 * k:4 * k + 4] = hist

    def launch(self, name, *a, nonblock=False):
        self._setup()
        if name == "pca_store":
            self.pcs[int(a[0])] = self.d["x_local"][:self.pl.MAX_Y]
        elif name == "pca_project":
            self._step(int(a[0]), 0, True)
        elif name == "dld_solve":
            self._solve()
            if os.environ.get("TEST_INVALID_RESIDUAL"):
                self.d["y_local"].fill(0)
        elif name == "dld_pca":
            m, nf = int(a[0]), int(a[1])
            assert 1 <= m <= 32
            for k in range(m):
                self._solve()
                self._step(nf, k, False)
        elif name == "dld_lanczos":
            m, j0 = int(a[0]), int(a[1])
            assert 1 <= m <= 32 and j0 + m <= self.pcs.shape[0]
            for k in range(m):
                self._solve()
                q, hist = self.dp.emulate_lanczos_step(self.S, self.pl.G, self.own, self.d["x_local"],
                                                       self.d["y_local"], self.pcs, j0 + k, self.d["pca_cfg"][0, 0])
                self.d["x_local"] = q
                self.d["pca_hist"][4 * k:4 * k + 4] = hist
                self.pcs[j0 + k] = q[:self.pl.MAX_Y]
        elif name == "lz_ritz":
            m, kb, col = int(a[0]), int(a[1]), int(a[2])
            S = self.S
            vec = np.zeros(self.LZ_L * S, f32)
            for r in range(S):
                vec[r * self.LZ_L:(r + 1) * self.LZ_L] = self.d["lz_in"][:, col * S + r]
            assert m * kb <= len(vec)
            for t in range(kb):
                acc = np.zeros((self.pl.MAX_Y, self.n), f32)
                for i in range(m):
                    acc = (acc + (vec[t * m + i] * self.pcs[i]).astype(f32)).astype(f32)
                self.d["lz_out"][t * self.pl.MAX_Y:(t + 1) * self.pl.MAX_Y] = acc
        else:
            raise AssertionError(f"unexpected launch {name}")
        return 0
'''


def main():
    with tempfile.TemporaryDirectory() as td:
        stub = os.path.join(td, "stub")
        os.makedirs(os.path.join(stub, "cerebras", "sdk", "runtime"))
        for p in ("cerebras", "cerebras/sdk", "cerebras/sdk/runtime"):
            open(os.path.join(stub, p, "__init__.py"), "w").close()
        with open(os.path.join(stub, "cerebras", "sdk", "runtime", "sdkruntimepybind.py"), "w") as f:
            f.write(FAKE_RT)
        cslc = os.path.join(td, "cslc")
        with open(cslc, "w") as f:
            f.write(FAKE_CSLC)
        os.chmod(cslc, 0o755)
        W = os.path.join(td, "w")
        os.makedirs(os.path.join(W, "sched"))
        mat = ["--K", "3000", "--leaves", "150", "--levels", "10"]
        bd = ["--x-homes", "balanced", "--y-homes", "balanced"]
        env = dict(os.environ, CSLC=cslc, PYTHONPATH=stub + os.pathsep + os.environ.get("PYTHONPATH", ""))
        run = lambda cmd: subprocess.run(cmd, cwd=W, env=env, capture_output=True, text=True)
        r = run([sys.executable, os.path.join(_HERE, "fused_gate.py"), *mat, "--S", "16", "--classes", "tail", *bd,
                 "--same-homes", "--chunks", "64", "--fused-chunks", "64", "--work", os.path.join(W, "sched")])
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        build = [sys.executable, os.path.join(_HERE, "compile_dld.py"), "--S", "16", *mat, "--combine", "1",
                 "--autozero", "1", "--colbuf", "2", *bd, "--fused", "--fused-scale", "counts:3", "--valp", "1",
                 "--packnz", "1", "--schedule", os.path.join(W, "sched", "fused_schedule.npz"), "--same-homes",
                 "--chunk", "64", "--pca", "60", "--local"]
        r = run(build)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        r = run([sys.executable, os.path.join(_HERE, "run_pca.py"), "--name", "out", "--npc", "4", "--m", "8",
                 "--runs", "40:1e-4,400:1e-6", "--lanczos", "60:1e-6:8", "--check", "--time-iters", "8"])
        out = r.stdout + r.stderr
        r2 = run([sys.executable, os.path.join(_HERE, "run_pca.py"), "--name", "out", "--npc", "3", "--runs", "none",
                  "--lanczos", "40:1e-6:16,40:1e-6:16:s", "--lanczos-seed", "2024",
                  "--skip-replay", "--output", "pcs.npz"])
        out2 = r2.stdout + r2.stderr
        lz_only = r2.returncode == 0 and "RESULT_LANCZOS" in out2 and "runs=0,lanczos_runs=2,PASS" in out2
        assert lz_only and "LANCZOS_WAFER" not in out2 and "PCA_OUTPUT," in out2, out2[-2000:]
        starts = [line.split("sha256=")[1] for line in out2.splitlines() if line.startswith("LANCZOS_START")]
        assert len(starts) == 2 and len(set(starts)) == 1
        destination = os.path.join(W, "pcs.npz")
        with np.load(destination, allow_pickle=False) as result:
            v, lam, rows = result["vec"], result["lam"], result["x_rows"]
            assert result["run"].item() == "lz1:40:1e-06:16:s"
            assert v.shape == (len(rows), 3) and v.dtype == np.float32 and len(np.unique(rows)) == len(rows)
            np.testing.assert_allclose(v.T @ v, np.eye(3), atol=1e-5)
            assert len(lam) == 3 and np.all(np.diff(lam) < 0)
        with open(destination, "rb") as f:
            valid = f.read()
        for fault in ("nan", "scale"):
            env["TEST_INVALID_RITZ"] = fault
            bad = run([sys.executable, os.path.join(_HERE, "run_pca.py"), "--name", "out", "--npc", "3",
                       "--runs", "none", "--lanczos", "40:1e-6:16", "--output", "pcs.npz"])
            assert (bad.returncode != 0 and "PCARES_INVALID" in bad.stdout
                    and any(x.startswith("RESULT_LANCZOS") and x.endswith("FAIL") for x in bad.stdout.splitlines()))
            if fault == "scale":
                assert "reason=component_basis" in bad.stdout
            with open(destination, "rb") as f:
                assert f.read() == valid
        del env["TEST_INVALID_RITZ"]
        device = [sys.executable, os.path.join(_HERE, "run_pca.py"), "--name", "out", "--npc", "3",
                  "--runs", "none", "--lanczos", "40:1e-6:16", "--residual-backend", "device", "--output", "device.npz"]
        checked = run(device)
        assert checked.returncode == 0 and "residual_backend=device" in checked.stdout, checked.stderr
        with np.load(os.path.join(W, "device.npz"), allow_pickle=False) as result:
            assert result["residual_backend"].item() == "device"
        env["TEST_INVALID_RESIDUAL"] = "1"
        paired = ["both" if v == "device" else v for v in device[:-1]]
        broken = run(paired + ["broken.npz"])
        assert broken.returncode != 0 and "PCA_RESIDUAL_PAIR," in broken.stdout
        assert not os.path.exists(os.path.join(W, "broken.npz"))
        del env["TEST_INVALID_RESIDUAL"]
        build[build.index("--pca") + 1] = "16"
        small = run(build)
        assert small.returncode == 0, small.stderr
        profile = run([sys.executable, os.path.join(_HERE, "run_pca.py"), "--name", "out", "--npc", "2",
                       "--runs", "none", "--lanczos", "15:1e-6:8", "--time-iters", "8"])
        timings = [line for line in profile.stdout.splitlines() if line.startswith("LANCZOS_TIME")]
        assert profile.returncode == 0 and len(timings) == 1 and timings[0].endswith("steps_per_launch=8"), (
            profile.stdout[-1200:], profile.stderr[-600:])
        print("  Small Lanczos build profiled with a supported batch width")
        print("  NaN and incorrectly scaled Ritz-vector readbacks rejected")
        print(f"  --runs none --lanczos only: {'OK' if lz_only else 'FAIL'}")
        if not lz_only:
            print(out2[-2000:])
        lines = [ln for ln in out.splitlines() if ln.startswith(("RESULT_PCA", "RESULT_LANCZOS", "PCARES_PC,run=lz",
                                                                  "PCARES_TIME", "LANCZOS_STEPS", "LANCZOS_WAFER"))]
        print("\n".join("  " + ln for ln in lines))
        ok = (lz_only and r.returncode == 0 and out.count("RESULT_PCA_STEP") == 2 and "RESULT_PCA_ALL" in out
              and [ln for ln in lines if ln.startswith("RESULT_PCA_ALL")][0].endswith("PASS")
              and any(ln.startswith("RESULT_LANCZOS") and ln.endswith("PASS") for ln in lines)
              and any(ln.startswith("LANCZOS_WAFER") for ln in lines))
        if r.returncode != 0:
            print(out[-3000:])
        print(f"run_pca.py with the stand-in runtime: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
