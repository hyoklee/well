#!/usr/bin/env python3
"""Check the Well paper's (arXiv:2412.00568) claims against the test split of
five Well datasets, read from the HDF5 files or from clio-core.

usage: well_verify.py <ref dir> [ds ...]  # <ref>/<dataset>/data/test/*.hdf5 (h5py)
       well_verify.py --cte [ds ...]     # the same files ingested by
                                         # omni/the_well.omni.yaml (cte_read.py)
The optional dataset names restrict the analysis to those datasets (one node's
share in the multi-node clio-fs run, bench/well/clio_fs/).
Prints one JSON document. Per dataset:
  - layout: trajectories, steps, resolution, dtypes, NaN/Inf counts
    (paper Table 1, Section 3 "fp32", "uniform grids, constant time steps");
  - persistence baseline (predict u(t+1) = u(t)): one-step VRMSE over the
    sliding windows used for Table 2 (history 4, so targets t = 4..T-1), and
    rollout VRMSE from the start of each trajectory averaged over steps 6-12
    and 13-30 (Table 3);
  - per-field one-step VRMSE (Figure 6 / Section 4.1: "concentrated in the
    pressure field" for turbulent_radiative_layer_2D);
  - test-split mean/std of every field against the dataset's stats.yaml.
VRMSE(u, v) = sqrt(<|u-v|^2> / (<|u-<u>|^2> + 1e-7)), <.> the spatial mean,
per channel (vector/tensor components are channels), averaged over samples,
then channels, as in the_well.benchmark.metrics.
"""
import json
import os
import sys
import time

import numpy as np

DATASETS = ["turbulent_radiative_layer_2D", "helmholtz_staircase",
            "viscoelastic_instability", "active_matter", "MHD_64"]
# Paper Table 1 (resolution, n_steps, n_traj over all splits).
TABLE1 = {"turbulent_radiative_layer_2D": ((128, 384), 101, 90),
          "helmholtz_staircase": ((1024, 256), 50, 512),
          "viscoelastic_instability": ((512, 512), None, 260),
          "active_matter": ((256, 256), 81, 360),
          "MHD_64": ((64, 64, 64), 100, 100)}
# Paper Table 2 (one-step test VRMSE): FNO, TFNO, U-net, CNextU-net.
TABLE2 = {"turbulent_radiative_layer_2D": (0.5001, 0.5016, 0.2418, 0.1956),
          "helmholtz_staircase": (0.00046, 0.00346, 0.01931, 0.02758),
          "viscoelastic_instability": (0.7116, 0.6999, 4.2986, 0.9368),
          "active_matter": (0.2623, 0.2572, 0.1034, 0.0474),
          "MHD_64": (0.3605, 0.3561, 0.1798, 0.1633)}
# Paper Table 3 (rollout test VRMSE, windows 6:12 and 13:30), same model order.
TABLE3 = {"turbulent_radiative_layer_2D": ((1.79, 3.54), (6.01, 10), (0.66, 1.04), (0.54, 1.01)),
          "helmholtz_staircase": ((0.002, 0.003), (0.011, 0.019), (0.057, 0.097), (0.110, 0.194)),
          "viscoelastic_instability": ((4.11, None), (0.93, None), (0.89, None), (0.52, None)),
          "active_matter": ((10, 10), (7.52, 4.72), (2.53, 2.62), (2.11, 2.71)),
          "MHD_64": ((1.24, 1.61), (1.25, 1.81), (1.65, 4.66), (1.30, 2.23))}
MODELS = ("FNO", "TFNO", "U-net", "CNextU-net")
HISTORY = 4
EPS = 1e-7


class Posix:
    """The downloaded files, read with h5py."""

    def __init__(self, root):
        import h5py
        self.h5py, self.root = h5py, root

    def files(self, ds):
        d = os.path.join(self.root, ds, "data", "test")
        return sorted(f for f in os.listdir(d) if f.endswith(".hdf5"))

    def _open(self, ds, fn):
        return self.h5py.File(os.path.join(self.root, ds, "data", "test", fn), "r")

    def attrs(self, ds, fn):
        with self._open(ds, fn) as f:
            return {k: _py(v) for k, v in f.attrs.items()}

    def fields(self, ds, fn):
        """{"t0_fields/density": (shape, dtype, time_varying)}"""
        out = {}
        with self._open(ds, fn) as f:
            for g in ("t0_fields", "t1_fields", "t2_fields"):
                if g in f:
                    for k, d in f[g].items():
                        out[f"{g}/{k}"] = (tuple(d.shape), str(d.dtype),
                                           bool(d.attrs.get("time_varying", True)))
        return out

    def time(self, ds, fn):
        with self._open(ds, fn) as f:
            return f["dimensions/time"][()]

    def read(self, ds, fn, field):
        with self._open(ds, fn) as f:
            return f[field][()]

    def stats(self, ds):
        import yaml
        for p in ("stats.yaml", "data/stats.yaml"):
            q = os.path.join(self.root, ds, p)
            if os.path.exists(q):
                return yaml.safe_load(open(q))
        return None


class Cte:
    """The same files in clio-core, through cte_read.py."""

    def __init__(self):
        import cte_read as cr
        self.cr = cr
        self.rows = cr.manifest()

    def files(self, ds):
        return sorted({r["path"].split("/")[-1] for r in self.rows
                       if r["path"].startswith(f"{ds}/data/test/") and r["path"].endswith(".hdf5")})

    def attrs(self, ds, fn):
        return self.cr.attributes(self.cr.file_tag(ds, fn))

    def fields(self, ds, fn):
        out = {}
        for t in self.cr.datasets(ds, fn):
            name = t.split(".hdf5/", 1)[1]
            if name.startswith(("t0_fields/", "t1_fields/", "t2_fields/")):
                dtype, shape = self.cr.shape(t)
                tv = self.cr.attributes(t).get("time_varying", True)
                out[name] = (shape, dtype, bool(tv))
        return out

    def time(self, ds, fn):
        return self.cr.read_array(self.cr.file_tag(ds, fn, "dimensions/time"))

    def read(self, ds, fn, field):
        return self.cr.read_array(self.cr.file_tag(ds, fn, field))

    def stats(self, ds):
        import yaml
        for p in ("stats.yaml", "data/stats.yaml"):
            b = self.cr.read_file(ds, p)
            if b is not None:
                return yaml.safe_load(b)
        return None


def _py(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return [_py(x) for x in v.tolist()] if v.dtype.kind in "SO" else v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def channels(a, n_spatial):
    """(B, T, *space, *comp) -> (B, T, C, *space)."""
    b, t = a.shape[:2]
    space = a.shape[2:2 + n_spatial]
    a = a.reshape(b, t, *space, -1)
    return np.moveaxis(a, -1, 2)


def vrmse(pred, true, axes):
    num = np.mean((pred - true) ** 2, axis=axes, dtype=np.float64)
    den = np.var(true, axis=axes, dtype=np.float64)
    return np.sqrt(num / (den + EPS))


def analyse(be, ds):
    t0 = time.time()
    files = be.files(ds)
    n_traj, steps, res, dtypes, nonfinite = 0, set(), set(), set(), 0
    nonuniform_time = repeated_time = 0
    # per channel accumulators
    one_step, roll = {}, {}
    moments = {}
    read_s = 0.0
    for fn in files:
        fields = be.fields(ds, fn)
        tarr = np.atleast_2d(np.asarray(be.time(ds, fn), dtype=np.float64))  # per trajectory if sample_varying
        for row in tarr:
            d = np.diff(row)
            if d.size and (d <= 0).any():
                repeated_time += 1
            elif d.size and d.max() / d.min() > 1.05:
                nonuniform_time += 1
        n_spatial, counted = None, False
        for name, (shape, dtype, tv) in sorted(fields.items()):
            dtypes.add(dtype)
            if not tv:
                continue
            tr = time.time()
            a = np.asarray(be.read(ds, fn, name))
            read_s += time.time() - tr
            rank = {"t0": 0, "t1": 1, "t2": 2}[name[:2]]
            n_spatial = a.ndim - 2 - rank
            if not counted:  # trajectories once per file, from its first time-varying field
                counted = True
                n_traj += a.shape[0]
                steps.add(a.shape[1])
                res.add(tuple(a.shape[2:2 + n_spatial]))
            nonfinite += int(a.size - np.count_nonzero(np.isfinite(a)))
            c = channels(a, n_spatial)              # B, T, C, *space
            del a
            axes = tuple(range(3, c.ndim))
            T = c.shape[1]
            # one-step persistence on every window with HISTORY frames of context
            if T > HISTORY:
                v = vrmse(c[:, HISTORY - 1:-1], c[:, HISTORY:], axes)   # B, T-H, C
                for ch in range(c.shape[2]):
                    key = f"{name}[{ch}]" if c.shape[2] > 1 else name
                    one_step.setdefault(key, []).append(v[:, :, ch].ravel())
            # rollout persistence from the start: prediction = frame HISTORY-1
            if T > HISTORY:
                v = vrmse(c[:, HISTORY - 1:HISTORY], c[:, HISTORY:], axes)  # B, T-H, C
                for ch in range(c.shape[2]):
                    key = f"{name}[{ch}]" if c.shape[2] > 1 else name
                    roll.setdefault(key, []).append(v[:, :, ch])
            for ch in range(c.shape[2]):
                key = f"{name}[{ch}]" if c.shape[2] > 1 else name
                x = c[:, :, ch].astype(np.float64)
                m = moments.setdefault(key, [0, 0.0, 0.0])
                m[0] += x.size; m[1] += x.sum(); m[2] += (x * x).sum()
            del c
    # aggregate
    os_ch = {k: float(np.mean(np.concatenate(v))) for k, v in one_step.items()}
    field_of = lambda k: k.split("[")[0]
    per_field = {}
    for k, v in os_ch.items():
        per_field.setdefault(field_of(k), []).append(v)
    per_field = {k: round(float(np.mean(v)), 4) for k, v in per_field.items()}
    persistence = float(np.mean(list(os_ch.values())))
    windows = {}
    for lo, hi in ((6, 12), (13, 30)):
        vals = []
        for k, lst in roll.items():
            # rollout step s (1-based) is column s-1; trajectories may differ in length
            parts = [x[:, lo - 1:hi] for x in lst if x.shape[1] >= lo]
            if not parts:
                continue
            vals.append(float(np.concatenate([p.mean(axis=1) for p in parts]).mean()))
        windows[f"{lo}:{hi}"] = round(float(np.mean(vals)), 4) if vals else None
    stats = be.stats(ds)
    stat_cmp = {}
    if stats:
        for k, (n, s1, s2) in moments.items():
            f = field_of(k).split("/")[1]
            mean, std = s1 / n, np.sqrt(max(s2 / n - (s1 / n) ** 2, 0))
            ref_m, ref_s = stats.get("mean", {}).get(f), stats.get("std", {}).get(f)
            if ref_m is None:
                continue
            ch = int(k.split("[")[1][:-1]) if "[" in k else None
            rm = np.ravel(ref_m)[ch] if ch is not None and np.ndim(ref_m) else ref_m
            rs = np.ravel(ref_s)[ch] if ch is not None and np.ndim(ref_s) else ref_s
            stat_cmp[k] = {"test_mean": round(mean, 5), "stats_mean": round(float(rm), 5),
                           "test_std": round(float(std), 5), "stats_std": round(float(rs), 5)}
    t1r, t2r = TABLE1[ds], TABLE2[ds]
    best = min(range(4), key=lambda i: t2r[i])
    return {
        "files": len(files), "test_trajectories": n_traj,
        "steps": sorted(steps), "resolution": [list(r) for r in sorted(res)],
        "dtypes": sorted(dtypes), "nonfinite_values": nonfinite,
        "time_rows_nonuniform_gt5pct": nonuniform_time,
        "time_rows_with_repeated_or_decreasing_stamp": repeated_time,
        "table1": {"resolution": list(t1r[0]), "n_steps": t1r[1], "n_traj_all_splits": t1r[2],
                   "test_fraction": round(n_traj / t1r[2], 3)},
        "persistence_one_step_vrmse": round(persistence, 4),
        "persistence_per_field": per_field,
        "persistence_rollout_vrmse": windows,
        "table2": dict(zip(MODELS, t2r)), "table2_best": MODELS[best],
        "models_worse_than_persistence": [m for m, x in zip(MODELS, t2r) if x > persistence],
        "table3": {m: dict(zip(("6:12", "13:30"), w)) for m, w in zip(MODELS, TABLE3[ds])},
        "stats_yaml_vs_test": stat_cmp,
        "timings": {"read_s": round(read_s, 3), "total_s": round(time.time() - t0, 3)},
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    be = Cte() if sys.argv[1] == "--cte" else Posix(sys.argv[1])
    t0 = time.time()
    want = sys.argv[2:] or DATASETS
    unknown = sorted(set(want) - set(DATASETS))
    if unknown:
        sys.exit(f"unknown dataset(s): {unknown}")
    out = {ds: analyse(be, ds) for ds in DATASETS if ds in want}
    read = sum(v["timings"]["read_s"] for v in out.values())
    out["timings"] = {"read_s": round(read, 3), "total_s": round(time.time() - t0, 3)}
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
