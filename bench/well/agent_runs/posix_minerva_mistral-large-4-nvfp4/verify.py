#!/usr/bin/env python
"""
verify.py -- Verify the claims of "The Well" paper (Ohana, McCabe et al., NeurIPS 2024
Datasets & Benchmarks, arXiv:2412.00568; text in paper.txt) against the actual data.

Inputs (read-only, in this directory):
  paper.txt          -- extracted text of the paper
  hf_inventory.json  -- Hugging Face file listing of every Well repository:
                        {dataset_repo: [{"path":..., "size": bytes}, ...]}
  data/<dataset>/data/test/*.hdf5  -- test split of 5 datasets
  data/<dataset>/stats.yaml        -- per-dataset normalization statistics

Run with:  /lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py

Everything printed is computed from the files above; paper values quoted in
comments/TABLE* constants are transcribed from paper.txt (line numbers noted).
"""
import json, os, glob, time, collections
import numpy as np
import h5py
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
INV = json.load(open(os.path.join(ROOT, "hf_inventory.json")))
EPS = 1e-7                      # epsilon of the paper's VRMSE (paper.txt line 2605, 2609-2612)
DS5 = ["turbulent_radiative_layer_2D", "helmholtz_staircase", "viscoelastic_instability",
       "active_matter", "MHD_64"]

# ---- paper Table 1 (paper.txt lines 125-144): resolution, n_steps, n_traj ----
TABLE1 = {
    "active_matter":               (("x","y"), (256, 256), 81,       360),
    "helmholtz_staircase":         (("x","y"), (1024, 256), 50,      512),
    "MHD_64":                      (("x","y","z"), (64, 64, 64), 100, 100),   # Table 1 row "MHD ... 64^3 and 256^3"
    "turbulent_radiative_layer_2D":(("x","y"), (128, 384), 101,      90),
    "viscoelastic_instability":    (("x","y"), (512, 512), "variable", 260),
}
# ---- paper Table 4 (lines 1624-1645): dataset sizes in GB ----
TABLE4_GB = {"active_matter": 51.3, "helmholtz_staircase": 52, "MHD_64": 72,
             "turbulent_radiative_layer_2D": 6.9, "viscoelastic_instability": 66}
# ---- paper Table 2 (lines 311-332): one-step test VRMSE, FNO/TFNO/U-net/CNextU-net ----
TABLE2 = {
    "active_matter":                [0.2623, 0.2572, 0.1034, 0.0474],
    "helmholtz_staircase":          [0.00046, 0.00346, 0.01931, 0.02758],
    "MHD_64":                       [0.3605, 0.3561, 0.1798, 0.1633],
    "turbulent_radiative_layer_2D": [0.5001, 0.5016, 0.2418, 0.1956],
    "viscoelastic_instability":     [0.7116, 0.6999, 4.2986, 0.9368],
}
# ---- paper Table 3 (lines 373-395): rollout VRMSE windows (6:12),(13:30) per model ----
TABLE3 = {
    "active_matter":                [(">10", ">10"), (7.52, 4.72), (2.53, 2.62), (2.11, 2.71)],
    "helmholtz_staircase":          [(0.002, 0.003), (0.011, 0.019), (0.057, 0.097), (0.110, 0.194)],
    "MHD_64":                       [(1.24, 1.61), (1.25, 1.81), (1.65, 4.66), (1.30, 2.23)],
    "turbulent_radiative_layer_2D": [(1.79, 3.54), (6.01, ">10"), (0.66, 1.04), (0.54, 1.01)],
    "viscoelastic_instability":     [(4.11, None), (0.93, None), (0.89, None), (0.52, None)],
}
MODELS = ["FNO", "TFNO", "U-net", "CNextU-net"]

out = []
def emit(s=""):
    print(s)
    out.append(s)

def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)

# =====================================================================================
emit("=" * 100)
emit("SECTION A -- Hugging Face inventory (hf_inventory.json) vs paper size claims")
emit("=" * 100)
emit(f"paper claims: '16 datasets', '15TB total', 'individual datasets ranging from 6.9GB to 5.1TB'"
     " (paper.txt lines 34, 74, 108-109); Table 4 lists generation sizes (lines 1624-1645).")
n_repos = len(INV)
tot_all = sum(f["size"] for fs in INV.values() for f in fs)
tot_h5 = sum(f["size"] for fs in INV.values() for f in fs if f["path"].endswith(".hdf5"))
emit(f"repositories in hf_inventory.json : {n_repos}")
for r in sorted(INV):
    emit(f"    {r}")
emit(f"total size, all files             : {tot_all/1e12:.3f} TB (10^12 B) = {tot_all/2**40:.3f} TiB")
emit(f"total size, *.hdf5 only           : {tot_h5/1e12:.3f} TB = {tot_h5/2**40:.3f} TiB")
per_ds = {ds: sum(f["size"] for f in fs) for ds, fs in INV.items()}
mn = min(per_ds, key=per_ds.get); mx = max(per_ds, key=per_ds.get)
emit(f"smallest repo: {mn} = {per_ds[mn]/1e9:.2f} GB ; largest repo: {mx} = {per_ds[mx]/1e9:.2f} GB = {per_ds[mx]/1e12:.2f} TB")
emit(f"  -> paper's '6.9GB to 5.1TB' matches paper Table 4 (6.9 GB turbulent_radiative_layer_2D, 5170 GB")
emit(f"     euler_multi_quadrants), NOT the HF inventory ({per_ds[mn]/1e9:.2f} GB ... {per_ds[mx]/1e12:.2f} TB).")
emit(f"sum of Table 4 sizes (lines 1624-1645) = {sum(TABLE4_GB.values()) + 157+283+311+570+5170+4580+154+186+110+358+256+547+754+268+829+745:.1f} GB"
     " ~ 15.5 TB  -> the '15 TB' figure matches Table 4's generation sizes,")
emit(f"   not the published HF repos ({tot_all/1e12:.2f} TB). MHD_256 (Table 4: 4580 GB) has NO repo in the inventory:")
emit(f"   MHD_256 in inventory? {'MHD_256' in INV} ; adding it to the inventory total gives {(tot_all+4.58e12)/1e12:.2f} TB.")

emit("\nper-dataset: HF total vs paper Table 4 (GB), and train/valid/test split (file counts and bytes):")
for ds in sorted(INV):
    fs = INV[ds]
    cnt = collections.Counter(); byt = collections.Counter()
    for f in fs:
        p = f["path"]
        if p.startswith("data/") and len(p.split("/")) > 2 and p.split("/")[1] in ("train", "valid", "test"):
            sp = p.split("/")[1]; cnt[sp] += 1; byt[sp] += f["size"]
        elif p.endswith(".hdf5"):
            cnt["other_hdf5"] += 1; byt["other_hdf5"] += f["size"]
    t4 = TABLE4_GB.get(ds, "")
    tot = sum(byt.values())
    fr = {sp: byt[sp] / tot for sp in ("train", "valid", "test") if tot}
    emit(f"  {ds:34s} HF={per_ds[ds]/1e9:9.2f} GB  Table4={str(t4):>6s}  "
         f"files t/v/te={cnt['train']}/{cnt['valid']}/{cnt['test']}  "
         f"bytes t/v/te = " + "/".join(f"{byt[s]/1e9:.2f}" for s in ("train","valid","test")) +
         f" GB  frac = " + "/".join(f"{fr.get(s,0):.4f}" for s in ("train","valid","test")) +
         (f"  other_hdf5={cnt['other_hdf5']} ({byt['other_hdf5']/1e9:.2f} GB)" if cnt["other_hdf5"] else ""))
emit("\nspecial / nonstandard entries in the inventory:")
for ds, fs in INV.items():
    for f in fs:
        p = f["path"]
        if "old_and_problematic" in p or p.endswith("full_stats.yaml") or (p.count("/") == 0 and p == "stats.yaml"):
            emit(f"  {ds}: {p}  ({f['size']/1e9:.3f} GB)")
emit("  MHD_64 train file anomaly: data/train/MHD_Ma_0.7_Ms_0.5.hdf5 is "
     f"{next(f['size'] for f in INV['MHD_64'] if f['path']=='data/train/MHD_Ma_0.7_Ms_0.5.hdf5')/1e9:.4f} GB "
     "while the other 9 train files are "
     f"{next(f['size'] for f in INV['MHD_64'] if f['path']=='data/train/MHD_Ma_0.7_Ms_0.7.hdf5')/1e9:.4f} GB each")

# =====================================================================================
emit()
emit("=" * 100)
emit("SECTION B -- Local test-split files: schema, dtypes, grids, time, NaNs, Table 1, splits, stats.yaml")
emit("=" * 100)
# paper claims: fp32 everywhere (lines 108-114, 1654), uniform grids + constant time steps
# (lines 109, 1504, 1654), no NaN (line 1504), HDF5 schema (lines 1527-1612),
# 0.8/0.1/0.1 split (lines 115-116, FAQ Q12 lines 1261-1268), Table 1 (lines 125-144).

t_start = time.perf_counter()
t_B0 = time.perf_counter()
bytes_B = 0
bytes_read = 0
nan_total = 0
inf_total = 0
schema_notes = collections.defaultdict(list)

per_ds_info = {}
for ds in DS5:
    files = sorted(glob.glob(os.path.join(DATA, ds, "data", "test", "*.hdf5")))
    emit(f"\n--- {ds}: {len(files)} test files")
    info = {"files": [], "B_test": 0}
    all_dtypes = collections.Counter()
    for fp in files:
        with h5py.File(fp, "r") as h:
            attrs = dict(h.attrs)
            B = int(attrs["n_trajectories"]); info["B_test"] += B
            nsd = int(attrs["n_spatial_dims"])
            sdims = list(h["dimensions"].attrs["spatial_dims"])
            # schema presence checks
            for key in ("dataset_name", "grid_type", "n_spatial_dims", "n_trajectories", "simulation_parameters"):
                if key not in attrs:
                    schema_notes[ds].append(f"{os.path.basename(fp)}: missing root attr {key}")
            if attrs.get("dataset_name") != ds:
                schema_notes[ds].append(f"{os.path.basename(fp)}: dataset_name={attrs.get('dataset_name')!r} != {ds}")
            for grp in ("dimensions", "boundary_conditions", "scalars", "t0_fields", "t1_fields", "t2_fields"):
                if grp not in h:
                    schema_notes[ds].append(f"{os.path.basename(fp)}: missing group {grp}")
            # time dataset
            tdset = h["dimensions/time"]
            t = tdset[:]
            all_dtypes[str(tdset.dtype)] += 1
            tvar = bool(tdset.attrs.get("sample_varying", False))
            if t.ndim == 1:
                d = np.diff(t.astype(np.float64))
                dt_rel = (d.max() - d.min()) / d.mean() if d.mean() != 0 else 0.0
                tinfo = f"time 1-D T={t.size} dt={d.mean():.6g} (rel spread {dt_rel:.2e}) sample_varying={tvar}"
                rows_uniform = True
            else:
                spreads = []
                for r in t:
                    d = np.diff(r.astype(np.float64))
                    spreads.append((d.max() - d.min()) / max(d.mean(), 1e-30))
                dt_rel = max(spreads)
                tinfo = (f"time 2-D {t.shape} (spec says float32(T), sample_varying=False) "
                         f"per-row dt rel spread max={dt_rel:.2e} sample_varying={tvar}")
                rows_uniform = dt_rel < 1e-4
            if tvar:
                schema_notes[ds].append(f"{os.path.basename(fp)}: dimensions/time has sample_varying=True, shape {t.shape} "
                                        "(spec B.3 line 1541-1543: time = float32(T), sample_varying=False)")
            # coordinate grids
            ginfo = []
            for dname in sdims:
                cd = h[f"dimensions/{dname}"]
                c = cd[:]
                all_dtypes[str(cd.dtype)] += 1
                dc = np.diff(c.astype(np.float64))
                gspread = (dc.max() - dc.min()) / dc.mean()
                ginfo.append(f"{dname}: n={c.size} [{c.min():.4g},{c.max():.4g}] dtype={cd.dtype} "
                             f"spacing={dc.mean():.6g} rel spread={gspread:.2e}")
                if str(cd.dtype) != "float32":
                    schema_notes[ds].append(f"{os.path.basename(fp)}: coordinate {dname} dtype={cd.dtype} (spec line 1544: float32)")
                if gspread > 1e-4:
                    schema_notes[ds].append(f"{os.path.basename(fp)}: grid {dname} NOT uniform (rel spread {gspread:.2e})")
            # fields
            finfo = []
            for grp in ("t0_fields", "t1_fields", "t2_fields"):
                for fn in h[grp].attrs["field_names"]:
                    dset = h[grp][fn]
                    all_dtypes[str(dset.dtype)] += 1
                    if str(dset.dtype) != "float32":
                        schema_notes[ds].append(f"{os.path.basename(fp)}: field {grp}/{fn} dtype={dset.dtype} (paper: fp32)")
                    if dset.shape[0] != B:
                        schema_notes[ds].append(f"{os.path.basename(fp)}: field {fn} B-dim {dset.shape[0]} != n_trajectories {B}")
                    tv = bool(dset.attrs.get("time_varying", False))
                    finfo.append(f"{grp}/{fn} {dset.shape} tv={tv}")
                    if tv:  # NaN/inf scan on time-varying fields (the data arrays)
                        u = dset[...]
                        bytes_read += u.nbytes
                        bytes_B += u.nbytes
                        nan_total += int(np.isnan(u).sum())
                        inf_total += int(np.isinf(u).sum())
            emit(f"  {os.path.basename(fp)}")
            emit(f"    attrs: " + ", ".join(f"{k}={v}" for k, v in attrs.items() if k != "simulation_parameters")
                 + f"  simulation_parameters={list(attrs['simulation_parameters'])}")
            emit(f"    {tinfo}")
            emit(f"    " + " | ".join(ginfo))
            emit(f"    fields: " + " ; ".join(finfo))
            info["files"].append({"path": fp, "B": B, "T": int(t.shape[-1]), "size": os.path.getsize(fp)})
    emit(f"  --> dtypes seen in {ds}: {dict(all_dtypes)}")
    emit(f"  --> test-split trajectories (sum of n_trajectories): {info['B_test']}")
    info["raw_per_traj"] = None
    # raw bytes per trajectory from the first file's field shapes
    with h5py.File(files[0], "r") as h:
        B0 = int(h.attrs["n_trajectories"])
        raw = 0
        for grp in ("t0_fields", "t1_fields", "t2_fields"):
            for fn in h[grp].attrs["field_names"]:
                d = h[grp][fn]
                if bool(d.attrs.get("time_varying", False)) and d.ndim >= 2 and d.shape[0] == B0:
                    raw += d.dtype.itemsize * d.size // B0
        info["raw_per_traj"] = raw
    per_ds_info[ds] = info

emit(f"\nNaN count over all time-varying field data in the 5 test splits: {nan_total}   inf count: {inf_total}")
emit("(paper line 1504: 'Data was analyzed to ensure there were no NaN')")
t_B1 = time.perf_counter()
emit(f"single full read pass over all time-varying field arrays (schema scan + NaN check): "
     f"{bytes_B/1e9:.2f} GB in {t_B1-t_B0:.1f} s = {bytes_B/1e9/(t_B1-t_B0):.3f} GB/s")
emit("\nschema deviations found:")
for ds, notes in schema_notes.items():
    seen = set()
    for n in notes:
        key = n.split(":")[1].strip()[:80]
        if key not in seen:
            seen.add(key)
            emit(f"  [{ds}] {n}")
if not schema_notes:
    emit("  none")

# ---- infer n_trajectories of train/valid files from inventory sizes (calibrated on test files) ----
emit()
emit("--- trajectory counts per split (test exact from attrs; train/valid inferred from HF sizes:")
emit("    B = round((size - overhead)/raw_per_traj), overhead calibrated on the local test files) ---")
split_summary = {}
for ds in DS5:
    info = per_ds_info[ds]
    # overhead model from test files (per-regime for viscoelastic: match by basename)
    def raw_for(path, base):
        # viscoelastic files differ by T; match raw per traj by basename against local test files
        if ds == "viscoelastic_instability":
            for fi in info["files"]:
                if os.path.basename(fi["path"]) == base:
                    with h5py.File(fi["path"], "r") as h:
                        B = int(h.attrs["n_trajectories"])
                        raw = 0
                        for grp in ("t0_fields", "t1_fields", "t2_fields"):
                            for fn in h[grp].attrs["field_names"]:
                                d = h[grp][fn]
                                if bool(d.attrs.get("time_varying", False)):
                                    raw += d.dtype.itemsize * d.size // B
                        return raw
        return info["raw_per_traj"]
    overheads = []
    for fi in info["files"]:
        overheads.append(fi["size"] - raw_for(fi["path"], os.path.basename(fi["path"])) * fi["B"])
    overhead = float(np.median(overheads))
    counts = {}
    for split in ("train", "valid", "test"):
        totB = 0; nfiles = 0; details = []
        for f in INV[ds]:
            p = f["path"]
            if p.startswith(f"data/{split}/") and p.endswith(".hdf5"):
                base = os.path.basename(p)
                raw = raw_for(None, base)
                Best = (f["size"] - overhead) / raw
                B = int(round(Best))
                totB += B; nfiles += 1
                details.append((base, B, Best))
        counts[split] = (nfiles, totB, details)
    # test exact
    counts["test"] = (len(info["files"]), info["B_test"],
                      [(os.path.basename(fi["path"]), fi["B"], float(fi["B"])) for fi in info["files"]])
    tot = sum(c[1] for c in counts.values())
    emit(f"  {ds}:")
    for split in ("train", "valid", "test"):
        n, b, det = counts[split]
        emit(f"    {split:5s}: {n:3d} files, ~{b:4d} trajectories ({b/tot*100:5.2f}%)")
    emit(f"    total ~{tot} trajectories   (paper Table 1 n_traj = {TABLE1[ds][3]})")
    for base, B, Best in counts["train"][2] + counts["valid"][2]:
        if abs(Best - round(Best)) > 0.15:
            emit(f"      NOTE {base}: size implies {Best:.2f} traj-equivalents (non-integer -> extra data or different T inside)")
    split_summary[ds] = {s: counts[s][1] for s in ("train", "valid", "test")}
    split_summary[ds]["total"] = tot

# ---- Table 1 check ----
emit("\n--- Table 1 (paper lines 125-144) vs data ---")
for ds in DS5:
    cs, res, nsteps, ntraj = TABLE1[ds]
    info = per_ds_info[ds]
    with h5py.File(info["files"][0]["path"], "r") as h:
        nsd = int(h.attrs["n_spatial_dims"])
        sdims = list(h["dimensions"].attrs["spatial_dims"])
        grid = tuple(h[f"dimensions/{d}"].shape[0] for d in sdims)
        Tset = sorted(set(fi["T"] for fi in info["files"]))
        # a time-varying field shape
        fgrp = "t0_fields"
        fn = h[fgrp].attrs["field_names"][0]
        fshape = h[fgrp][fn].shape
    res_ok = grid == res
    emit(f"  {ds}: CS={sdims} (paper {cs}) grid={grid} (paper {res}) match={res_ok}; "
         f"n_steps per test file={Tset} (paper {nsteps}); "
         f"n_traj total~{split_summary[ds]['total']} (paper {ntraj})")

# ---- stats.yaml vs test-split recomputation ----
emit("\n--- stats.yaml vs recomputed test-split statistics (mean/std/rms and their _delta = consecutive-frame diff) ---")
for ds in DS5:
    sypaths = sorted(glob.glob(os.path.join(DATA, ds, "**", "stats.yaml"), recursive=True))
    for syp in sypaths:
        sy = yaml.safe_load(open(syp))
        emit(f"  {ds} :: {os.path.relpath(syp, DATA)}  keys={list(sy.keys())}")
        # internal identity rms^2 = mean^2 + std^2
        def flat(v):
            return np.array(v, dtype=np.float64).ravel()
        idok = []
        for fld in sy["mean"]:
            if "rms" not in sy or fld not in sy.get("rms", {}) or fld not in sy.get("std", {}):
                continue
            m, s, r = flat(sy["mean"][fld]), flat(sy["std"][fld]), flat(sy["rms"][fld])
            if m.size == s.size == r.size:
                idok.append(np.allclose(r**2, m**2 + s**2, rtol=1e-3, atol=1e-12))
        emit(f"    internal identity rms^2=mean^2+std^2 holds for all fields with rms present: {all(idok) if idok else 'n/a (no rms key)'}")
        # recompute on test split
        stats = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # sum, sumsq, n  per comp handled via lists
        acc = {}
        for fp in sorted(glob.glob(os.path.join(DATA, ds, "data", "test", "*.hdf5"))):
            with h5py.File(fp, "r") as h:
                for grp in ("t0_fields", "t1_fields", "t2_fields"):
                    for fn in h[grp].attrs["field_names"]:
                        d = h[grp][fn]
                        if not bool(d.attrs.get("time_varying", False)):
                            continue
                        u = d[...].astype(np.float64)
                        B, T = u.shape[0], u.shape[1]
                        nsd = int(h.attrs["n_spatial_dims"])
                        C = int(np.prod(u.shape[2 + nsd:])) if u.ndim > 2 + nsd else 1
                        ur = u.reshape(B, T, -1, C)
                        a = acc.setdefault(fn, [np.zeros(C), np.zeros(C), 0, np.zeros(C), np.zeros(C), 0])
                        a[0] += ur.sum(axis=(0, 1, 2)); a[1] += (ur ** 2).sum(axis=(0, 1, 2)); a[2] += ur.size / C
                        ud = np.diff(ur, axis=1)
                        a[3] += ud.sum(axis=(0, 1, 2)); a[4] += (ud ** 2).sum(axis=(0, 1, 2)); a[5] += ud.size / C
        emit(f"    {'field':14s} {'stat':10s} {'stats.yaml':>12s} {'test recomputed':>16s} {'rel diff':>10s}")
        for fn, a in acc.items():
            if fn not in sy["mean"]:
                continue
            n = a[2]
            mean = a[0] / n; rms = np.sqrt(a[1] / n); std = np.sqrt(a[1] / n - mean ** 2)
            nd = a[5]
            meand = a[3] / nd; rmsd = np.sqrt(a[4] / nd); stdd = np.sqrt(a[4] / nd - meand ** 2)
            for stat, yamlv, comp in (("mean", sy["mean"].get(fn), mean), ("std", sy.get("std", {}).get(fn), std),
                                      ("rms", sy.get("rms", {}).get(fn), rms), ("mean_delta", sy.get("mean_delta", {}).get(fn), meand),
                                      ("std_delta", sy.get("std_delta", {}).get(fn), stdd),
                                      ("rms_delta", sy.get("rms_delta", {}).get(fn), rmsd)):
                if yamlv is None:
                    continue
                yv = np.array(yamlv, dtype=np.float64).ravel()
                if yv.size != comp.size:
                    continue
                rd = np.abs(comp - yv) / np.maximum(np.abs(yv), 1e-30)
                emit(f"    {fn:14s} {stat:10s} {yv[0]:12.5g} {comp[0]:16.5g} {np.median(rd):10.2e} (median over comps, first comp shown)")

# =====================================================================================
emit()
emit("=" * 100)
emit("SECTION C -- VRMSE baselines on the test splits (paper Tables 2 & 3, metric def. lines 2607-2614)")
emit("VRMSE(u,v) = sqrt( <|u-v|^2> / (<|u-ubar|^2> + 1e-7) ),  <.> = spatial mean, ubar = spatial mean of u.")
emit("Baselines: PERSISTENCE (next frame = current frame; one-step, and rollout from t=0),")
emit("           SPATIAL-MEAN predictor (sanity check: must give ~1).")
emit("Fields: all time_varying fields (paper: time-invariant fields are inputs, not targets, line 1620-1622).")
emit("=" * 100)

def field_stats(u, nsd):
    """u: (B,T, spatial..., comps...) float64. Returns per-frame E2 (pred=frame t), V2 arrays and comp info."""
    B, T = u.shape[0], u.shape[1]
    spatial_axes = tuple(range(2, 2 + nsd))
    comp_ndim = u.ndim - 2 - nsd
    comp_axes = tuple(range(2 + nsd, u.ndim))
    Ns = int(np.prod(u.shape[2:2 + nsd]))
    C = int(np.prod(u.shape[2 + nsd:])) if comp_ndim else 1
    ur = u.reshape(B, T, -1, C)
    return ur, spatial_axes, comp_axes, Ns, C

vrmse_results = {}
tC = time.perf_counter()
for ds in DS5:
    emit(f"\n--- {ds}")
    # accumulators per field
    onestep = {}   # field -> [sumE2, sumV2, nframes, sum_perframe_vrmse]
    onestep_comp = {}  # field -> (sumE2_c[C], sumV2_c[C], nframes)
    rollout = {}   # field -> {k: [sumE2, sumV2, ntraj]}
    nan_ds = 0
    for fp in sorted(glob.glob(os.path.join(DATA, ds, "data", "test", "*.hdf5"))):
        with h5py.File(fp, "r") as h:
            nsd = int(h.attrs["n_spatial_dims"])
            for grp in ("t0_fields", "t1_fields", "t2_fields"):
                for fn in h[grp].attrs["field_names"]:
                    d = h[grp][fn]
                    if not bool(d.attrs.get("time_varying", False)):
                        continue
                    u = d[...].astype(np.float64)
                    bytes_read += u.nbytes
                    nan_ds += int(np.isnan(u).sum())
                    ur, sax, cax, Ns, C = field_stats(u, nsd)
                    B, T = ur.shape[0], ur.shape[1]
                    name = f"{grp}/{fn}"
                    # ---- one-step persistence: predict u_{t+1} = u_t ----
                    d1 = ur[:, 1:] - ur[:, :-1]                      # (B,T-1,Ns,C)
                    E2 = (d1 ** 2).sum(axis=(2, 3)) / Ns              # (B,T-1) spatial mean of sum over comps
                    v = ur[:, 1:]
                    vm = v.mean(axis=2, keepdims=True)
                    V2 = ((v - vm) ** 2).sum(axis=(2, 3)) / Ns
                    a = onestep.setdefault(name, [0.0, 0.0, 0, 0.0])
                    a[0] += E2.sum(); a[1] += V2.sum(); a[2] += E2.size
                    a[3] += np.sqrt(E2 / (V2 + EPS)).sum()
                    ac = onestep_comp.setdefault(name, [np.zeros(C), np.zeros(C), 0])
                    for c in range(C):
                        ac[0][c] += (d1[:, :, :, c] ** 2).sum() / Ns
                        vc = v[:, :, :, c]
                        ac[1][c] += ((vc - vc.mean(axis=2, keepdims=True)) ** 2).sum() / Ns
                    ac[2] += (B * (T - 1))
                    # ---- rollout persistence from t=0: pred at step k = u_0 ----
                    r = rollout.setdefault(name, {})
                    u0 = ur[:, 0:1]
                    for k in range(1, T):
                        dk = ur[:, k] - u0[:, 0]                     # (B,Ns,C)
                        E2k = (dk ** 2).sum(axis=(1, 2)) / Ns        # (B,)
                        vk = ur[:, k]                                # (B,Ns,C)
                        V2k = ((vk - vk.mean(axis=1, keepdims=True)) ** 2).sum(axis=(1, 2)) / Ns
                        b = r.setdefault(k, [0.0, 0.0, 0])
                        b[0] += E2k.sum(); b[1] += V2k.sum(); b[2] += B
    # ---- aggregate ----
    emit(f"  one-step persistence VRMSE (test split), per field and averaged:")
    fields_v = []
    fields_v_frameavg = []
    fields_v_comp = []
    for name, a in onestep.items():
        pooled = np.sqrt((a[0] / a[2]) / (a[1] / a[2] + EPS))
        frameavg = a[3] / a[2]
        ac = onestep_comp[name]
        comp_v = np.sqrt((ac[0] / ac[2]) / (ac[1] / ac[2] + EPS))
        emit(f"    {name:28s} pooled={pooled:.6f}  frame-avg={frameavg:.6f}  per-comp-avg={comp_v.mean():.6f}")
        fields_v.append(pooled); fields_v_frameavg.append(frameavg); fields_v_comp.append(comp_v.mean())
    emit(f"  ==> dataset one-step persistence VRMSE (mean over fields): pooled={np.mean(fields_v):.6f} "
         f"frame-avg={np.mean(fields_v_frameavg):.6f} per-comp={np.mean(fields_v_comp):.6f}")
    emit(f"      paper Table 2 (FNO/TFNO/U-net/CNextU-net): {TABLE2[ds]}")
    # rollout windows
    emit(f"  rollout persistence (pred = frame 0) VRMSE by step k, then windows 6:12 and 13:30:")
    maxT = max(max(r.keys()) for r in rollout.values())
    kgrid = {}
    for k in range(1, maxT + 1):
        vals = []
        for name, r in rollout.items():
            if k in r:
                b = r[k]
                vals.append(np.sqrt((b[0] / b[2]) / (b[1] / b[2] + EPS)))
        if vals:
            kgrid[k] = np.mean(vals)
    ks = sorted(kgrid)
    emit("    k: " + " ".join(f"{k}:{kgrid[k]:.4g}" for k in ks))
    w1 = [kgrid[k] for k in ks if 6 <= k <= 12]
    w2 = [kgrid[k] for k in ks if 13 <= k <= 30]
    emit(f"    window 6:12  mean VRMSE = {np.mean(w1):.6f}  (k covered: {min(k for k in ks if 6<=k<=12)}..{max(k for k in ks if 6<=k<=12)})")
    if w2:
        emit(f"    window 13:30 mean VRMSE = {np.mean(w2):.6f}  (k covered: {min(k for k in ks if 13<=k<=30)}..{max(k for k in ks if 13<=k<=30)}, maxT={maxT})")
    else:
        emit(f"    window 13:30: no steps available (maxT={maxT})")
    emit(f"    paper Table 3 windows (6:12,13:30) per model: {TABLE3[ds]}")
    vrmse_results[ds] = {"onestep": float(np.mean(fields_v)), "onestep_frameavg": float(np.mean(fields_v_frameavg)),
                         "w612": float(np.mean(w1)), "w1330": float(np.mean(w2)) if w2 else None,
                         "kgrid": {int(k): float(v) for k, v in kgrid.items()}}
    emit(f"  NaNs in this dataset's test fields: {nan_ds}")

# sanity check of the metric: predict per-frame spatial mean -> VRMSE ~ 1
ds = "turbulent_radiative_layer_2D"
emit(f"\n--- metric sanity check on {ds}: predictor = per-frame spatial mean of the target (paper: score = 1)")
vals = []
for fp in sorted(glob.glob(os.path.join(DATA, ds, "data", "test", "*.hdf5")))[:2]:
    with h5py.File(fp, "r") as h:
        nsd = int(h.attrs["n_spatial_dims"])
        for grp in ("t0_fields", "t1_fields", "t2_fields"):
            for fn in h[grp].attrs["field_names"]:
                d = h[grp][fn]
                if not bool(d.attrs.get("time_varying", False)):
                    continue
                u = d[...].astype(np.float64)
                ur, sax, cax, Ns, C = field_stats(u, nsd)
                v = ur[:, 1:]
                vm = v.mean(axis=2, keepdims=True)
                E2 = ((v - vm) ** 2).sum(axis=(2, 3)) / Ns
                V2 = E2.copy()
                vals.append(np.sqrt(E2 / (V2 + EPS)).mean())
emit(f"  VRMSE(spatial-mean predictor) = {np.mean(vals):.8f}  (expect ~1)")

# helmholtz periodicity check: U(t)=u*exp(-i w t), 50 steps span one period -> frame 49 == frame 0
emit("\n--- helmholtz_staircase: 50 steps span one temporal period T=2pi/omega (paper line 1961); frame 49 vs frame 0:")
with h5py.File(sorted(glob.glob(os.path.join(DATA, "helmholtz_staircase", "data", "test", "*.hdf5")))[0], "r") as h:
    w = float(h.attrs["omega"]); t = h["dimensions/time"][:].astype(np.float64)
    emit(f"  omega={w:.6f}, 2pi/omega={2*np.pi/w:.4f}, time span = {t[-1]-t[0]:.4f}, dt={(t[-1]-t[0])/(t.size-1):.6f} (=T/49)")
    for fn in ("pressure_re", "pressure_im"):
        u = h[f"t0_fields/{fn}"][...]
        emit(f"  max|{fn}[:,49]-{fn}[:,0]| = {np.abs(u[:,49]-u[:,0]).max():.3e}  (rel to rms {np.sqrt((u**2).mean()):.3f})")

tC_end = time.perf_counter()

# =====================================================================================
emit()
emit("=" * 100)
emit("SECTION D -- local files: counts, bytes, read time")
emit("=" * 100)
allfiles = sorted(glob.glob(os.path.join(DATA, "**", "*"), recursive=True))
allfiles = [f for f in allfiles if os.path.isfile(f)]
tot_bytes = sum(os.path.getsize(f) for f in allfiles)
nh5 = sum(1 for f in allfiles if f.endswith(".hdf5"))
emit(f"local files under data/: {len(allfiles)} total, {nh5} hdf5; sum of file sizes = {tot_bytes/1e9:.3f} GB ({tot_bytes/2**30:.3f} GiB)")
emit(f"(prompt says 68 files / 26.5 GB: 63 hdf5 + 5 stats.yaml = 68; the nested MHD_64/data/stats.yaml is a 69th file)")
emit(f"field bytes read for NaN scan + VRMSE: {bytes_read/1e9:.2f} GB")
emit(f"wall time for Sections B+C (all local file reads + computations): {tC_end-tC:.1f} s "
     f"=> {bytes_read/1e9/(tC_end-tC):.2f} GB/s of field data processed")
emit(f"total script wall time: {time.perf_counter()-t_start:.1f} s")

emit()
emit("=" * 100)
emit("SECTION E -- summary of VRMSE results vs paper Tables 2/3")
emit("=" * 100)
emit(f"{'dataset':32s} {'persistence 1-step':>18s} {'paper T2 min(best)':>18s} {'persistence w6:12':>18s} {'persistence w13:30':>18s}")
for ds in DS5:
    r = vrmse_results[ds]
    emit(f"{ds:32s} {r['onestep']:18.6f} {min(TABLE2[ds]):18.6f} {r['w612']:18.6f} "
         f"{(r['w1330'] if r['w1330'] is not None else float('nan')):18.6f}")

# save machine-readable report next to the script
with open(os.path.join(ROOT, "verify_report.txt"), "w") as f:
    f.write("\n".join(out))
with open(os.path.join(ROOT, "verify_results.json"), "w") as f:
    json.dump({"vrmse": vrmse_results, "split_traj": split_summary,
               "inventory_total_bytes": tot_all, "per_repo_bytes": per_ds}, f, indent=1, default=str)
print("\nwrote verify_report.txt and verify_results.json")
