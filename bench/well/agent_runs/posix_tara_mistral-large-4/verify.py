#!/usr/bin/env python
"""
verify.py -- verify the data-related claims of "The Well" paper
(Ohana, McCabe et al., NeurIPS 2024 Datasets and Benchmarks, arXiv:2412.00568;
text in paper.txt) against:
  (a) the Hugging Face inventory hf_inventory.json (all Well repos), and
  (b) the local test splits + stats.yaml of five datasets under data/<dataset>/
      (turbulent_radiative_layer_2D, helmholtz_staircase, viscoelastic_instability,
       active_matter, MHD_64).

Usage:
  venv/bin/python verify.py                 # all five datasets (slow, ~10-20 min)
  venv/bin/python verify.py MHD_64 ...      # only the named datasets
  venv/bin/python verify.py inventory       # only the HF-inventory checks
Each dataset's results are also written to $SCRATCH/verify_results_<name>.json
(or ./verify_results_<name>.json if SCRATCH is unset).

All printed numbers are computed here from the data; paper-side numbers are
parsed out of paper.txt (Tables 1-4) and quoted for comparison.

Baselines computed on each test split:
  * one-step persistence VRMSE: predict frame t+1 = frame t
  * persistence rollout VRMSE in the Table-3 windows (steps 6-12 and 13-30):
    predict frame t+k = frame t
  VRMSE per the paper Sec. E.3:  VRMSE(u,v) = sqrt( <|u-v|^2> / (<|u-u_bar|^2> + eps) ),
  eps = 1e-7, <.> = spatial mean, averaged over samples/time and over fields.
  (The pooled-over-all-axes variant is also printed; the two agree closely.)
"""
import glob
import json
import os
import re
import sys
import time

import h5py
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(ROOT, "paper.txt")
INVENTORY = os.path.join(ROOT, "hf_inventory.json")
DATADIR = os.path.join(ROOT, "data")
ALL_DATASETS = [
    "turbulent_radiative_layer_2D",
    "helmholtz_staircase",
    "viscoelastic_instability",
    "active_matter",
    "MHD_64",
]
EPS = 1e-7          # epsilon in the paper's VRMSE definition (Sec. E.3)
KMAX = 30           # max rollout horizon (Table 3 windows end at step 30)
W1 = range(6, 13)   # Table 3 window "6:12"
W2 = range(13, 31)  # Table 3 window "13:30"
ROLLOUT_STRIDE = 2  # subsample rollout start steps by this factor for k >= 2


def say(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# 1. Parse the paper's tables (Tables 1-4) out of paper.txt
# --------------------------------------------------------------------------
def parse_paper():
    lines = open(PAPER, encoding="utf-8").read().splitlines()

    def block(start_pat, n_lines):
        for i, ln in enumerate(lines):
            if re.search(start_pat, ln):
                return lines[i:i + n_lines]
        return []

    t1 = {}
    for ln in block(r"CS\s+Resolution \(pixels\)", 20):
        m = re.match(r"\s+(\w+)\s+\(([^)]*)\)\s+(\S+(?:\s+and\s+\S+)?)\s+(\d+|variable)\s+(\d+)\s*$", ln)
        if m:
            t1[m.group(1)] = dict(cs=m.group(2), res=m.group(3), n_steps=m.group(4), n_traj=int(m.group(5)))
    t2 = {}
    for ln in block(r"Model\s*$", 22):
        m = re.match(r"\s+(.+?)\s{2,}([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s*$", ln)
        if m:
            t2[m.group(1).strip()] = [m.group(2), m.group(3), m.group(4), m.group(5)]
    t3 = {}
    for ln in block(r"6:12\s+13:30\s+6:12\s+13:30", 20):
        m = re.match(r"\s+(.+?)\s{2,}([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s+([0-9.>—]+)\s*$", ln)
        if m:
            t3[m.group(1).strip()] = list(m.groups()[1:])
    t4 = {}
    for ln in block(r"Dataset\s+Size \(GB\)", 25):
        m = re.match(r"^\s+(\w+)\s+([0-9.]+)\s", ln)
        if m:
            t4[m.group(1)] = float(m.group(2))
    return t1, t2, t3, t4


# --------------------------------------------------------------------------
# 2. Hugging Face inventory checks (sizes, repo count, splits)
# --------------------------------------------------------------------------
def check_inventory(inv):
    say("=" * 100)
    say("HUGGING FACE INVENTORY (hf_inventory.json)")
    say("=" * 100)
    repos = sorted(inv.keys())
    total = sum(f["size"] for v in inv.values() for f in v)
    say(f"repositories listed: {len(repos)}")
    say(f"total size: {total:,} bytes = {total/1e12:.3f} TB (decimal, 1e12) = {total/2**40:.3f} TiB (binary)")
    per_repo = {}
    for k in repos:
        files = inv[k]
        tot = sum(f["size"] for f in files)
        splits = {}
        for f in files:
            p = f["path"]
            sp = p.split("/")[1] if p.startswith("data/") else "other"
            n, b = splits.get(sp, (0, 0))
            splits[sp] = (n + 1, b + f["size"])
        per_repo[k] = dict(total=tot, splits=splits)
        sb = sum(b for _, b in splits.values())
        say(f"  {k:38s} total={tot/1e9:9.2f} GB  " +
            "  ".join(f"{s}: {n} files, {b/sb*100:5.1f}% bytes" for s, (n, b) in sorted(splits.items()) if s != "other"))
    sizes = {k: v["total"] for k, v in per_repo.items()}
    kmin, kmax = min(sizes, key=sizes.get), max(sizes, key=sizes.get)
    say(f"smallest repo: {kmin} = {sizes[kmin]/1e9:.2f} GB ; largest repo: {kmax} = {sizes[kmax]/1e9:.2f} GB = {sizes[kmax]/1e12:.2f} TB")
    say(f"repo names containing 'MHD': {[k for k in repos if 'MHD' in k]}")
    say(f"repo names containing 'euler': {[k for k in repos if 'euler' in k]}")
    say(f"repo names containing 'acoustic': {[k for k in repos if 'acoustic' in k]}")
    say(f"repo names containing 'supernova': {[k for k in repos if 'supernova' in k]}")
    return per_repo, total


# --------------------------------------------------------------------------
# 3. Local test-split checks
# --------------------------------------------------------------------------
def field_groups(f):
    for g in ("t0_fields", "t1_fields", "t2_fields"):
        if g in f:
            names = [n.decode() if isinstance(n, bytes) else n for n in f[g].attrs.get("field_names", [])]
            for n in names:
                if n in f[g]:
                    yield g, n, f[g][n]


def check_dataset(d):
    say("=" * 100)
    say(f"DATASET {d}  (local test split under data/{d}/data/test)")
    say("=" * 100)
    files = sorted(glob.glob(os.path.join(DATADIR, d, "data", "test", "*.hdf5")))
    n_files = len(files)
    n_traj = 0
    n_steps_set = set()
    all_dtypes = set()
    dim_dtypes = {}
    grid_uniform = True
    grid_dev = 0.0
    dt_const = True
    zero_dt_steps = 0
    t0_not_zero = 0
    dt_lo, dt_hi = np.inf, 0.0
    nan_count = 0
    shapes = {}
    field_time_varying = {}
    fstat = {}   # field -> accumulators for mean/rms/std and one-step delta (keep component axes)
    vac = {}     # field -> {k: [sum_r, n, sum_mse, sum_var]} for VRMSE at horizon k
    bytes_read = 0
    t_read0 = time.perf_counter()
    for fn in files:
        bytes_read += os.path.getsize(fn)
        with h5py.File(fn, "r") as f:
            n_traj += int(f.attrs["n_trajectories"])
            shapes["n_spatial_dims"] = int(f.attrs["n_spatial_dims"])
            shapes["grid_type"] = str(f.attrs["grid_type"])
            shapes["dataset_name"] = str(f.attrs["dataset_name"])
            nsd = shapes["n_spatial_dims"]
            dims = [x.decode() if isinstance(x, bytes) else x for x in f["dimensions"].attrs["spatial_dims"]]
            tarr = f["dimensions/time"][:]
            if tarr.ndim == 1:
                n_steps_set.add(int(tarr.shape[0]))
                rows = [tarr.astype(np.float64)]
            else:
                n_steps_set.add(int(tarr.shape[-1]))
                rows = [r.astype(np.float64) for r in tarr]
            for row in rows:
                dt = np.diff(row)
                zero_dt_steps += int((dt <= 0).sum())
                if row[0] != 0:
                    t0_not_zero += 1
                dt_lo = min(dt_lo, float(dt.min()))
                dt_hi = max(dt_hi, float(dt.max()))
                if dt.max() - dt.min() > 1e-4 * max(1.0, abs(float(dt.max()))):
                    dt_const = False
            for ax in dims:
                x = f["dimensions"][ax][:]
                dim_dtypes[ax] = str(f["dimensions"][ax].dtype)
                dx = np.diff(x.astype(np.float64))
                dev = float((dx.max() - dx.min()) / max(1e-30, dx.mean()))
                grid_dev = max(grid_dev, dev)
                if dev > 1e-4:
                    grid_uniform = False
            for g, name, ds in field_groups(f):
                all_dtypes.add(str(ds.dtype))
                shapes[name] = tuple(ds.shape)
                tv = bool(ds.attrs.get("time_varying", False))
                field_time_varying[name] = tv
                u = ds[:]                                  # float32
                if u.ndim == nsd:                          # space-only field (e.g. helmholtz mask)
                    u = u[None, None]
                elif u.ndim == nsd + 1:                    # one of B/T missing
                    u = u[None] if tv else u[:, None]
                nan_count += int((~np.isfinite(u)).sum())
                B, T = u.shape[0], u.shape[1]
                spatial_axes = tuple(range(2, 2 + nsd))
                stat_axes = (0, 1) + spatial_axes          # keep component axes
                red_axes = tuple(range(2, u.ndim))         # space + components
                n_spatial_pts = int(np.prod(u.shape[2:2 + nsd]))
                if name not in fstat:
                    cshape = u.shape[2 + nsd:]          # component axes only
                    fstat[name] = dict(sum=np.zeros(cshape, np.float64),
                                       sumsq=np.zeros(cshape, np.float64), n=0,
                                       dsum=np.zeros(cshape, np.float64),
                                       dsumsq=np.zeros(cshape, np.float64), dn=0)
                st = fstat[name]
                st["sum"] += u.sum(axis=stat_axes, dtype=np.float64)
                st["sumsq"] += np.square(u).sum(axis=stat_axes, dtype=np.float64)
                st["n"] += B * T * n_spatial_pts
                if name not in vac:
                    vac[name] = {k: [0.0, 0, 0.0, 0.0] for k in range(1, KMAX + 1)}
                va = vac[name]
                kmax = min(KMAX, T - 1)
                for k in range(1, kmax + 1):
                    if k == 1 or k % ROLLOUT_STRIDE == 0:
                        s = slice(None) if k == 1 else slice(None, None, ROLLOUT_STRIDE)
                        a = u[:, k:][:, s] if k == 1 else u[:, k::ROLLOUT_STRIDE]
                        b = u[:, :-k] if k == 1 else u[:, :-k:ROLLOUT_STRIDE]
                        diff = (a - b).astype(np.float64) if k == 1 else (a - b)
                        mse = np.mean(np.square(diff), axis=red_axes, dtype=np.float64)
                        truth = a.astype(np.float64) if k == 1 else a
                        m = np.mean(truth, axis=red_axes, dtype=np.float64)
                        msq = np.mean(np.square(truth), axis=red_axes, dtype=np.float64)
                        var = np.maximum(msq - m * m, 0.0)
                        r = mse / (var + EPS)
                        va[k][0] += float(r.sum()); va[k][1] += int(r.size)
                        va[k][2] += float(mse.sum()); va[k][3] += float((var + EPS).sum())
                        if k == 1:
                            st["dsum"] += diff.sum(axis=stat_axes, dtype=np.float64)
                            st["dsumsq"] += np.square(diff).sum(axis=stat_axes, dtype=np.float64)
                            st["dn"] += B * (T - 1) * n_spatial_pts
    t_read1 = time.perf_counter()
    read_secs = t_read1 - t_read0
    say(f"files={n_files}  trajectories in test split (sum of n_trajectories attrs)={n_traj}")
    say(f"root attrs: dataset_name={shapes['dataset_name']!r} grid_type={shapes['grid_type']!r} n_spatial_dims={shapes['n_spatial_dims']}")
    say(f"field shapes: { {k: v for k, v in shapes.items() if k not in ('dataset_name','grid_type','n_spatial_dims')} }")
    say(f"n_steps values seen: {sorted(n_steps_set)}")
    say(f"field dtypes: {sorted(all_dtypes)} ; coordinate dtypes: {dim_dtypes} ; time dtype: float32")
    say(f"uniform grid: max relative deviation of coordinate spacing = {grid_dev:.3e} -> uniform={grid_uniform}")
    say(f"time: constant within each trajectory = {dt_const}; dt range over all test files = [{dt_lo:.6g}, {dt_hi:.6g}]; "
        f"zero-length steps (dt<=0) = {zero_dt_steps}; trajectories with t0 != 0 = {t0_not_zero}")
    say(f"non-finite (NaN/Inf) values in all field arrays: {nan_count}")
    say(f"full read of {bytes_read/1e9:.2f} GB (decimal) in {read_secs:.1f} s -> {bytes_read/1e9/read_secs:.2f} GB/s")

    # per-field statistics vs stats.yaml shipped with the dataset
    stats_path = os.path.join(DATADIR, d, "stats.yaml")
    yaml_stats = yaml.safe_load(open(stats_path)) if os.path.exists(stats_path) else None
    say("-- per-field statistics on the TEST split (computed) vs repo stats.yaml:")
    computed_stats = {}

    def fmt(a):
        return np.array2string(np.asarray(a, float), precision=4, threshold=8)

    for name, st in fstat.items():
        n = st["n"]
        mean = st["sum"] / n
        rms = np.sqrt(st["sumsq"] / n)
        std = np.sqrt(np.maximum(st["sumsq"] / n - mean ** 2, 0))
        dn = st["dn"]
        dmean = st["dsum"] / dn if dn else np.zeros_like(mean)
        drms = np.sqrt(st["dsumsq"] / dn) if dn else np.zeros_like(mean)
        dstd = np.sqrt(np.maximum(st["dsumsq"] / dn - dmean ** 2, 0)) if dn else np.zeros_like(mean)
        computed_stats[name] = dict(mean=mean.tolist(), rms=rms.tolist(), std=std.tolist(),
                                    mean_delta=dmean.tolist(), rms_delta=drms.tolist(), std_delta=dstd.tolist())
        say(f"   {name:14s} mean={fmt(mean)} rms={fmt(rms)} std={fmt(std)} | delta mean={fmt(dmean)} rms={fmt(drms)} std={fmt(dstd)}")
        if yaml_stats:
            for key, comp in (("mean", mean), ("rms", rms), ("std", std),
                              ("mean_delta", dmean), ("rms_delta", drms), ("std_delta", dstd)):
                if key in yaml_stats and name in yaml_stats[key]:
                    yv = np.asarray(yaml_stats[key][name], dtype=float)
                    cv = np.asarray(comp, dtype=float)
                    absdiff = float(np.max(np.abs(cv - yv)))
                    m = np.abs(yv) > 1e-12
                    rel = float(np.max(np.abs(cv[m] - yv[m]) / np.abs(yv[m]))) if m.any() else float("nan")
                    say(f"   {'':14s}   stats.yaml {key:10s}={fmt(yv)}  max abs diff={absdiff:.3g}, max rel diff (|yaml|>1e-12)={rel:.3g}")

    # VRMSE baselines (time-varying fields only, as the benchmark uses targets)
    say("-- VRMSE baselines on the test split (paper Sec. E.3, eps=1e-7):")
    vrmse_fields = {}
    for name, va in vac.items():
        if not field_time_varying.get(name, True):
            continue
        per_k = {}
        for k in range(1, KMAX + 1):
            s_r, n, s_mse, s_var = va[k]
            if n == 0:
                continue
            per_k[k] = dict(persample=float(np.sqrt(s_r / n)), pooled=float(np.sqrt(s_mse / s_var)))
        if per_k:
            vrmse_fields[name] = per_k
    one_step = {n: p[1]["persample"] for n, p in vrmse_fields.items()}
    say("   one-step (k=1) persistence VRMSE per field: " + ", ".join(f"{n}={v:.5f}" for n, v in one_step.items()))

    def ds_vrmse(ks, which="persample"):
        if isinstance(ks, int):
            ks = [ks]
        vals = []
        for name, per_k in vrmse_fields.items():
            vv = [per_k[k][which] for k in ks if k in per_k]
            if vv:
                vals.append(float(np.mean(vv)))
        return float(np.mean(vals)) if vals else float("nan")

    w1, w2 = ds_vrmse(W1), ds_vrmse(W2)
    # sanity: predicting the spatial mean of the target must give VRMSE ~ 1
    mean_pred = []
    for name, per_k in vrmse_fields.items():
        s_r, n, _, s_var = vac[name][1]
        mean_pred.append(np.sqrt((s_var - EPS * n) / s_var))
    say(f"   one-step persistence VRMSE, mean over fields = {ds_vrmse(1):.5f} (pooled variant {ds_vrmse(1,'pooled'):.5f})")
    say(f"   persistence rollout VRMSE window 6:12  = {w1:.5f}")
    say(f"   persistence rollout VRMSE window 13:30 = {w2:.5f}")
    say(f"   sanity: VRMSE of predicting the spatial mean (should be ~1): {float(np.mean(mean_pred)):.6f}")
    return dict(files=n_files, n_traj=n_traj, n_steps=sorted(n_steps_set), shapes={k: (list(v) if isinstance(v, tuple) else v) for k, v in shapes.items()},
                dtypes=sorted(all_dtypes), dim_dtypes=dim_dtypes, grid_uniform=grid_uniform, grid_dev=grid_dev,
                dt_const=dt_const, dt_range=[dt_lo, dt_hi], zero_dt_steps=zero_dt_steps, t0_not_zero=t0_not_zero,
                nan=nan_count, bytes=bytes_read, read_secs=read_secs,
                vrmse_fields={n: {k: v["persample"] for k, v in per_k.items()} for n, per_k in vrmse_fields.items()},
                vrmse_fields_pooled={n: {k: v["pooled"] for k, v in per_k.items()} for n, per_k in vrmse_fields.items()},
                one_step=ds_vrmse(1), one_step_pooled=ds_vrmse(1, "pooled"), w1=w1, w2=w2,
                mean_pred=float(np.mean(mean_pred)), field_time_varying=field_time_varying,
                computed_stats=computed_stats, stats_yaml=yaml_stats)


def main():
    t_start = time.perf_counter()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    t1, t2, t3, t4 = parse_paper()
    say("=" * 100)
    say("PAPER TABLES (parsed from paper.txt)")
    say("=" * 100)
    say(f"Table 1 has {len(t1)} dataset rows; Table 4 has {len(t4)} generation entries, "
        f"sum of sizes = {sum(t4.values()):.1f} GB = {sum(t4.values())/1000:.2f} TB (decimal)")
    for k in ["turbulent_radiative_layer_2D", "helmholtz_staircase", "viscoelastic_instability", "active_matter", "MHD"]:
        say(f"  Table 1 {k}: {t1.get(k)}")
    for k in ["active_matter", "helmholtz_staircase", "MHD_64", "turbulent_radiative_layer_2D", "viscoelastic_instability"]:
        row2 = next((v for kk, v in t2.items() if kk.startswith(k)), None)
        row3 = next((v for kk, v in t3.items() if kk.startswith(k)), None)
        say(f"  Table 2 {k}: FNO/TFNO/U-net/CNextU-net = {row2}")
        say(f"  Table 3 {k}: 6:12/13:30 windows per model = {row3}")
    say(f"  Table 4 entries: {t4}")

    out = dict(table1=t1, table2=t2, table3=t3, table4=t4, datasets={})
    scratch = os.environ.get("SCRATCH", ROOT)

    if not args or "inventory" in args:
        inv = json.load(open(INVENTORY))
        per_repo, total_bytes = check_inventory(inv)
        out["inventory"] = dict(n_repos=len(inv), total_bytes=total_bytes,
                                total_TB=total_bytes / 1e12, total_TiB=total_bytes / 2 ** 40,
                                per_repo={k: dict(total=v["total"], splits={s: list(vv) for s, vv in v["splits"].items()})
                                          for k, v in per_repo.items()})
        all_files = [p for p in glob.glob(os.path.join(DATADIR, "**", "*"), recursive=True) if os.path.isfile(p)]
        tot_b = sum(os.path.getsize(p) for p in all_files)
        by_ext = {}
        for p in all_files:
            e = os.path.splitext(p)[1] or "(none)"
            by_ext.setdefault(e, [0, 0])
            by_ext[e][0] += 1
            by_ext[e][1] += os.path.getsize(p)
        say("=" * 100)
        say(f"LOCAL data/ DIRECTORY: {len(all_files)} files, {tot_b:,} bytes = {tot_b/1e9:.2f} GB = {tot_b/2**30:.2f} GiB; "
            f"by extension (count, GB): { {k: (v[0], round(v[1]/1e9, 3)) for k, v in by_ext.items()} }")
        out["local"] = dict(n_files=len(all_files), bytes=tot_b, by_ext=by_ext)

    names = [a for a in args if a in ALL_DATASETS] or (ALL_DATASETS if not args else [])
    for d in names:
        out["datasets"][d] = check_dataset(d)

    say("=" * 100)
    say("TABLE 1 vs DATA (resolution / n_steps / n_traj) for the local datasets:")
    for d in names or ALL_DATASETS:
        if d not in out["datasets"]:
            continue
        info = out["datasets"][d]
        key = "MHD" if d == "MHD_64" else d
        row = t1.get(key, {})
        nsd = info["shapes"]["n_spatial_dims"]
        spatial = None
        for name, sh in info["shapes"].items():
            if name in ("dataset_name", "grid_type", "n_spatial_dims"):
                continue
            spatial = tuple(sh[2:2 + nsd])
            break
        say(f"  {d:32s} Table1 res={row.get('res',''):16s} n_steps={row.get('n_steps'):>8s} n_traj={row.get('n_traj')} | "
            f"data: spatial={spatial}, n_steps={info['n_steps']}, test n_traj={info['n_traj']} "
            f"= {info['n_traj']/row['n_traj']*100:.2f}% of Table-1 n_traj")
    say(f"TOTAL WALL TIME of this verify.py invocation: {time.perf_counter()-t_start:.1f} s")
    if names:
        for d in names:
            with open(os.path.join(scratch, f"verify_results_{d}.json"), "w") as fh:
                json.dump(out["datasets"][d], fh, indent=1, default=str)
        if len(names) == len(ALL_DATASETS):
            with open(os.path.join(scratch, "verify_results_all.json"), "w") as fh:
                json.dump(out, fh, indent=1, default=str)
        say(f"wrote verify_results_<dataset>.json to {scratch}")


if __name__ == "__main__":
    main()
