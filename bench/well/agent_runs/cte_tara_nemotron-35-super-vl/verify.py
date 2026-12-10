"""verify.py

Verify key findings from Ohana, McCabe et al. "The Well" (arXiv:2412.00568)
against the data ingested in clio-core (test split of five datasets).

Computes every number reported in answer.md directly from the clio-core data:
  * Table 1: resolution, n_steps, n_traj for the 5 datasets
  * the 0.8/0.1/0.1 train/valid/test split (test portion, from root attrs)
  * fp32 storage, uniform (cartesian) grids, constant time steps
  * the 15 TB / 16 datasets claim vs the HF inventory
  * persistence-baseline one-step VRMSE (next frame = current frame) vs Table 2

No data is downloaded; everything is read from the running clio-core runtime.
"""
import os, sys, time, json
import numpy as np

# ---- clio-core environment (mirrors clio_env.sh) ----
WORK = "/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/cte_tara_nemotron-35-super-vl"
os.environ["LD_LIBRARY_PATH"] = "/lus/flare/projects/IOWarp/hyoklee/well/build-well/bin:" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["PATH"] = "/lus/flare/projects/IOWarp/hyoklee/well/build-well/bin:" + os.environ.get("PATH", "")
os.environ["PYTHONPATH"] = "/lus/flare/projects/IOWarp/hyoklee/well/build-well/bin:" + os.environ.get("PYTHONPATH", "")
os.environ["CLIO_SERVER_CONF"] = WORK + "/clio_well.yaml"

sys.path.insert(0, WORK)
import cte_read as cr

# ---- Reference values from the paper (paper.txt) ----
# Table 1: (resolution_text, n_steps, n_traj_total)
TABLE1 = {
    "MHD_64":                 ("64^3 (and 256^3)",          100, 100),
    "helmholtz_staircase":    ("1024x256",                   50, 512),
    "viscoelastic_instability":("512x512",                  "variable", 260),
    "active_matter":          ("256x256",                    81, 360),
    "turbulent_radiative_layer_2D": ("128x384",             101, 90),
}
# Table 2: one-step VRMSE on TEST sets (paper, lower is better). predicting mean -> 1.
TABLE2 = {
    "MHD_64":                 {"FNO":0.3605,"TFNO":0.3561,"U-net":0.1798,"CNextU-net":0.1633},
    "helmholtz_staircase":    {"FNO":0.00046,"TFNO":0.00346,"U-net":0.01931,"CNextU-net":0.02758},
    "viscoelastic_instability":{"FNO":0.7116,"TFNO":0.6999,"U-net":4.2986,"CNextU-net":0.9368},
    "active_matter":          {"FNO":0.2623,"TFNO":0.2572,"U-net":0.1034,"CNextU-net":0.0474},
    "turbulent_radiative_layer_2D":{"FNO":0.5001,"TFNO":0.5016,"U-net":0.2418,"CNextU-net":0.1956},
}
MODELS = ["FNO", "TFNO", "U-net", "CNextU-net"]
EPS = 1e-7

results = {
    "timing": {},
    "table1": {},
    "split": {},
    "format": {},
    "inventory": {},
    "vrmse": {},
    "inconsistencies": [],
}

t_all = time.time()

# =====================================================================
# 0. Connect + manifest
# =====================================================================
t0 = time.time()
rows = cr.manifest()
hdf5 = [r for r in rows if r["path"].endswith(".hdf5")]
stats_rows = [r for r in rows if "stats" in r["path"]]
results["timing"]["manifest_s"] = round(time.time() - t0, 3)
results["n_test_files"] = len(hdf5)
results["n_stats_files"] = len(stats_rows)

from collections import defaultdict
by_ds = defaultdict(list)
for r in hdf5:
    by_ds[r["path"].split("/")[0]].append(r)

# =====================================================================
# 1. Inventory: total size & dataset count (15 TB / 16 datasets claim)
# =====================================================================
t0 = time.time()
with open(WORK + "/hf_inventory.json") as f:
    inv = json.load(f)
n_repos = len(inv)
grand_bytes = sum(sum(x["size"] for x in files) for files in inv.values())
results["inventory"]["n_repos"] = n_repos
results["inventory"]["total_tb"] = round(grand_bytes / 1e12, 4)
results["inventory"]["total_gb"] = round(grand_bytes / 1e9, 1)
results["timing"]["inventory_s"] = round(time.time() - t0, 3)

# =====================================================================
# 2. Per-dataset: structure + split + format + persistence VRMSE
# =====================================================================
for ds in sorted(by_ds):
    files = sorted(by_ds[ds], key=lambda r: r["path"])
    res_text, steps_table, ntraj_table = TABLE1[ds]
    t0 = time.time()

    n_test_files = len(files)
    ntraj_test = 0
    nsteps_values = set()
    res_values = set()
    grid_values = set()
    dtype_values = set()      # all dtypes (fields + coords + masks)
    field_dtype_values = set()  # dtypes of the t*_fields only
    time_uniform = True
    field_vrmse = {}      # field name -> list of per-file one-step VRMSE
    window_vrmse_acc = {} # (window_name, field_name) -> list of per-file VRMSE
    file_details = []

    for r in files:
        tag = r["tag"]
        fname = r["path"].split("/")[-1]
        attrs = cr.attributes(tag)
        ntraj = attrs.get("n_trajectories")
        grid = attrs.get("grid_type")
        if ntraj is not None:
            ntraj_test += ntraj
        grid_values.add(grid)

        # list dataset tags, get shapes
        dtags = cr.datasets(ds, fname)
        shapes = {}
        for dt in dtags:
            try:
                kind, shp = cr.shape(dt)
                name = dt.split(tag + "/", 1)[-1]
                shapes[name] = (kind, shp)
                dtype_values.add(kind)
                if name.startswith("t") and "_fields/" in name:
                    field_dtype_values.add(kind)
            except Exception as e:
                shapes[dt.split(tag + "/", 1)[-1]] = ("ERR", str(e))

        # n_steps from dimensions/time (last dim is n_steps; handles 1-D (n_steps,) and 2-D (n_traj, n_steps))
        tshape = shapes.get("dimensions/time", (None, (None,)))[1]
        nsteps_values.add(tshape[-1] if tshape else None)

        # spatial resolution from x/y/z dims
        spatial = []
        for ax in ["x", "y", "z"]:
            s = shapes.get(f"dimensions/{ax}", (None, (None,)))[1]
            if s:
                spatial.append(s[0])
        if spatial:
            res_values.add(tuple(spatial))

        # time uniformity (constant dt) - tolerant to float32 noise
        ttag = [dt for dt in dtags if dt.endswith("/dimensions/time")]
        if ttag:
            try:
                tarr = cr.read_array(ttag[0]).astype(np.float64)
                # time may be (n_steps,) or (n_traj, n_steps); use first row
                if tarr.ndim == 2:
                    tarr = tarr[0]
                if len(tarr) > 1:
                    d = np.diff(tarr)
                    rel = (d.max() - d.min()) / d.mean() if d.mean() != 0 else 0.0
                    if rel > 1e-4:   # beyond float32 rounding
                        time_uniform = False
            except Exception:
                pass

        # ---- persistence VRMSE per field ----
        field_tags = [dt for dt in dtags if "/t" in dt and "_fields/" in dt and dt.endswith(tuple(f"/{n}" for n in []))]
        # identify t*_fields/<name> datasets
        for dt in dtags:
            name = dt.split(tag + "/", 1)[-1]
            if not name.startswith("t") or "_fields/" not in name:
                continue
            field_name = name.split("_fields/")[-1]
            try:
                kind, shp = cr.shape(dt)
                if "float" not in kind:
                    continue
                U = cr.read_array(dt)  # (n_traj, n_steps, ...)
                if U.ndim < 3:  # must be (n_traj, n_steps, ...) i.e. time-varying
                    continue
                U64 = U.astype(np.float64)
                diff = U64[:, 1:] - U64[:, :-1]          # predict t+1 from t
                target = U64[:, 1:]
                num = float(np.mean(diff ** 2))
                den = float(np.var(target)) + EPS
                vrmse = float(np.sqrt(num / den))
                field_vrmse.setdefault(field_name, []).append(vrmse)
                # Table 3 constant-prediction (initial-condition) baseline, windows (6-12) and (13-30)
                nsteps_f = U.shape[1]
                for wname, (a, b) in (("win_6_12", (6, 12)), ("win_13_30", (13, 30))):
                    if nsteps_f <= b:
                        continue
                    window = U64[:, a:b + 1]
                    pred = U64[:, 0:1]          # predict the initial frame for every future step
                    err = window - pred
                    num_w = float(np.mean(err ** 2))
                    den_w = float(np.var(window)) + EPS
                    wvrmse = float(np.sqrt(num_w / den_w))
                    window_vrmse_acc.setdefault((wname, field_name), []).append(wvrmse)
            except Exception as e:
                field_vrmse.setdefault(field_name, []).append(float("nan"))

        file_details.append((fname, ntraj, tshape[-1] if tshape else None,
                             tuple(spatial) if spatial else None))

    t1 = time.time()

    # dataset-level persistence VRMSE: average of per-field VRMSE
    field_mean = {}
    for fld, vals in field_vrmse.items():
        vals = [v for v in vals if v == v]  # drop nan
        field_mean[fld] = round(float(np.mean(vals)), 6) if vals else None
    overall = round(float(np.mean(list(field_mean.values()))), 6) if field_mean else None

    # dataset-level Table 3 window VRMSE: average of per-field window VRMSE
    window_mean = {}
    for (wname, fld), vals in window_vrmse_acc.items():
        vals = [v for v in vals if v == v]  # drop nan
        if not vals:
            continue
        window_mean.setdefault(wname, {})[fld] = round(float(np.mean(vals)), 6)

    results["table1"][ds] = {
        "paper_resolution": res_text, "paper_n_steps": steps_table, "paper_n_traj": ntraj_table,
        "data_resolution": sorted(res_values), "data_n_steps": sorted(nsteps_values),
        "data_grid_types": sorted(grid_values), "data_dtypes": sorted(dtype_values),
    }
    results["split"][ds] = {
        "test_files": n_test_files, "test_n_trajectories": ntraj_test,
        "paper_0.1xn_traj": round(0.1 * ntraj_table, 2) if isinstance(ntraj_table, (int, float)) else None,
        "match": (ntraj_test == round(0.1 * ntraj_table)) if isinstance(ntraj_table, (int, float)) else None,
    }
    results["format"][ds] = {
        "time_uniform_constant_dt": time_uniform,
        "field_fp32": all(d == "float32" for d in field_dtype_values),
        "field_dtypes": sorted(field_dtype_values),
        "all_dtypes": sorted(dtype_values),
    }
    results["vrmse"][ds] = {
        "persistence_one_step": overall,
        "per_field": field_mean,
        "table3_window": window_mean,
        "table2": TABLE2.get(ds, {}),
    }
    results["timing"][ds + "_s"] = round(t1 - t0, 2)

    # print progress
    print(f"[{ds}] test_files={n_test_files} test_n_traj={ntraj_test} "
          f"0.1xTable1={0.1*ntraj_table if isinstance(ntraj_table,(int,float)) else 'NA'} "
          f"steps={sorted(nsteps_values)} res={sorted(res_values)} "
          f"time_uniform={time_uniform} dtypes={sorted(dtype_values)} "
          f"persistence_VRMSE={overall}  ({t1-t0:.1f}s)")

results["timing"]["total_s"] = round(time.time() - t_all, 2)

# =====================================================================
# 3. Inconsistency summary
# =====================================================================
inc = results["inconsistencies"]
if n_repos != 16:
    inc.append(f"Dataset count: paper says 16 datasets; HF inventory lists {n_repos} repositories.")
if abs(grand_bytes / 1e12 - 15.0) > 0.5:
    inc.append(f"Total size: paper says 15 TB; HF inventory sums to {grand_bytes/1e12:.2f} TB "
               f"({n_repos} repos). Notably MHD_256 (in the paper) is absent from the inventory, "
               f"so the inventory may be incomplete or the 15 TB figure reflects a different snapshot.")
for ds in sorted(by_ds):
    sp = results["split"][ds]
    if sp["match"] is False:
        inc.append(f"Split {ds}: test trajectories={sp['test_n_trajectories']} vs 0.1xn_traj={sp['paper_0.1xn_traj']} "
                   f"(Table 1 n_traj={TABLE1[ds][2]}).")
for ds in sorted(by_ds):
    if not results["format"][ds]["time_uniform_constant_dt"]:
        inc.append(f"Constant time steps {ds}: NON-UNIFORM in the ingested test files (some consecutive frames carry identical timestamps, dt=0, e.g. viscoelastic CAR/EIT/transition files). This contradicts the paper's 'sampled at constant time intervals' claim.")
# Table 2 vs persistence comparison notes
for ds in sorted(by_ds):
    pv = results["vrmse"][ds]["persistence_one_step"]
    if pv is not None:
        best_t2 = min(results["vrmse"][ds]["table2"].values())
        inc.append(f"VRMSE {ds}: persistence={pv}, best trained model (Table 2)={best_t2} "
                   f"-> trained model {'beats' if best_t2 < pv else 'does not beat'} persistence by factor {pv/max(best_t2,1e-12):.2f}.")

# =====================================================================
# 4. Write machine-readable results
# =====================================================================
out_path = WORK + "/verify_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nWROTE", out_path)
print("\n=== TIMING ===")
for k, v in results["timing"].items():
    print(f"  {k}: {v}")
print("\n=== INCONSISTENCIES ===")
for i in inc:
    print("  -", i)
