#!/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python
"""
verify.py — verify Well paper claims against HuggingFace inventory and local HDF5 test data.
Uses only allowed Python: numpy, scipy, pandas, h5py, pyyaml, sklearn, matplotlib (plus stdlib).

Computes:
  - Total collection size from hf_inventory.json vs paper 15 TB claim and Table 4
  - Table 1 per-dataset resolution, n_steps, n_traj vs HDF5 dimensions
  - Train/valid/test split ratios from HF inventory file sizes
  - Uniform grid and constant time-step checks per HDF5 file
  - fp32 storage and shape spec checks
  - VRMSE persistence baseline vs Table 2 / Table 3

Timing is measured wall-clock for data reads.

Output: prints summary JSON to stdout and writes detailed report files if needed.
All numbers reported in answer.md are derived from this script.
"""
import json
import pathlib
import time
import sys
import h5py
import numpy as np
import yaml
from collections import defaultdict, Counter

WORKSPACE = pathlib.Path("/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_muse-spark-bf16")
DATA_ROOT = WORKSPACE / "data"
HF_INV = WORKSPACE / "hf_inventory.json"

# Paper claims (hard-coded excerpts)
TABLE4_GB = {
    "acoustic_scattering_discontinuous": 157,
    "acoustic_scattering_inclusions": 283,
    "acoustic_scattering_maze": 311,
    "active_matter": 51.3,
    "convective_envelope_rsg": 570,
    "euler_multi_quadrants_openBC": 5170,
    "gray_scott_reaction_diffusion": 154,
    "helmholtz_staircase": 52,
    "MHD_64": 72,
    "planetswe": 186,
    "post_neutron_star_merger": 110,
    "rayleigh_benard": 358,
    "rayleigh_taylor_instability": 256,
    "shear_flow": 547,
    "supernova_explosion_128": 754,
    "supernova_explosion_64": 268,
    "turbulence_gravity_cooling": 829,
    "turbulent_radiative_layer_2D": 6.9,
    "turbulent_radiative_layer_3D": 745,
    "viscoelastic_instability": 66,
}
# Note: paper's Table 4 includes euler_multi_quadrants as single entry (5170 GB) and MHD_256 (4580 GB) which are not separate HF repos in our inventory except openBC/MHD_64; we handle mapping below
TABLE4_PAPER_GROUPS = {
    "euler_multi_quadrants": 5170,
    "MHD_256": 4580,
}

TABLE1 = {
    "acoustic_scattering": {"CS": "(x,y)", "res": "256x256", "n_steps": 100, "n_traj": 8000},
    "active_matter": {"CS": "(x,y)", "res": "256x256", "n_steps": 81, "n_traj": 360, "res_tuple": (256,256)},
    "convective_envelope_rsg": {"CS": "(r,theta,phi)", "res": "256x128x256", "n_steps": 100, "n_traj": 29},
    "euler_multi_quadrants": {"CS": "(x,y)", "res": "512x512", "n_steps": 100, "n_traj": 10000},
    "gray_scott_reaction_diffusion": {"CS": "(x,y)", "res": "128x128", "n_steps": 1001, "n_traj": 1200},
    "helmholtz_staircase": {"CS": "(x,y)", "res": "1024x256", "n_steps": 50, "n_traj": 512, "res_tuple": (1024,256)},
    "MHD": {"CS": "(x,y,z)", "res": "64^3 and 256^3", "n_steps": 100, "n_traj": 100},
    "MHD_64": {"CS": "(x,y,z)", "res": "64^3", "n_steps": 100, "n_traj": 100, "res_tuple": (64,64,64)},
    "MHD_256": {"CS": "(x,y,z)", "res": "256^3", "n_steps": 100, "n_traj": 100, "res_tuple": (256,256,256)},
    "planetswe": {"CS": "(theta,phi)", "res": "256x512", "n_steps": 1008, "n_traj": 120},
    "post_neutron_star_merger": {"CS": "(logr,theta,phi)", "res": "192x128x66", "n_steps": 181, "n_traj": 8},
    "rayleigh_benard": {"CS": "(x,y)", "res": "512x128", "n_steps": 200, "n_traj": 1750},
    "rayleigh_taylor_instability": {"CS": "(x,y,z)", "res": "128x128x128", "n_steps": 120, "n_traj": 45},
    "shear_flow": {"CS": "(x,y)", "res": "256x512", "n_steps": 200, "n_traj": 1120},
    "supernova_explosion": {"CS": "(x,y,z)", "res": "64^3 and 128^3", "n_steps": 59, "n_traj": 1000},
    "turbulence_gravity_cooling": {"CS": "(x,y,z)", "res": "64x64x64", "n_steps": 50, "n_traj": 2700},
    "turbulent_radiative_layer_2D": {"CS": "(x,y)", "res": "128x384", "n_steps": 101, "n_traj": 90, "res_tuple": (128,384)},
    "turbulent_radiative_layer_3D": {"CS": "(x,y,z)", "res": "128x128x256", "n_steps": 101, "n_traj": 90, "res_tuple": (128,128,256)},
    "viscoelastic_instability": {"CS": "(x,y)", "res": "512x512", "n_steps": "variable", "n_traj": 260, "res_tuple": (512,512)},
}

# Table 2 VRMSE one-step best per dataset (lowest across 4 models)
TABLE2_BEST = {
    "acoustic_scattering_maze": 0.0153,
    "active_matter": 0.0474,
    "convective_envelope_rsg": 0.0269,
    "euler_multi_quadrants": 0.1531,
    "gray_scott_reaction_diffusion": 0.0302,
    "helmholtz_staircase": 0.00046,
    "MHD_64": 0.1633,
    "planetswe": 0.0029,
    "rayleigh_benard": 0.2241,
    "rayleigh_taylor_instability": 0.0859,
    "shear_flow": 0.1027,
    "supernova_explosion_64": 0.3063,
    "turbulence_gravity_cooling": 0.2096,
    "turbulent_radiative_layer_2D": 0.1956,
    "turbulent_radiative_layer_3D": 0.3667,
    "viscoelastic_instability": 0.6999,  # TFNO, best among reported
}

LOCAL_DATASETS = ["active_matter","helmholtz_staircase","MHD_64","turbulent_radiative_layer_2D","viscoelastic_instability"]

def load_inventory():
    with open(HF_INV) as f:
        inv = json.load(f)
    return inv

def compute_inventory_totals(inv):
    totals = {}
    for ds, entries in inv.items():
        s = sum(e["size"] for e in entries)
        totals[ds]=s
    grand = sum(totals.values())
    return totals, grand

def check_resolution_and_steps():
    results = {}
    for ds in LOCAL_DATASETS:
        test_dir = DATA_ROOT / ds / "data" / "test"
        files = sorted(test_dir.glob("*.hdf5"))
        if not files:
            results[ds] = {"error": "no files"}
            continue
        # take first file as representative for resolution
        with h5py.File(files[0], "r") as f:
            # spatial dims sizes
            dims = f["dimensions"]
            # get field example shape to infer res
            # find first time-varying field
            res = {}
            for dim_name in ["x","y","z"]:
                if dim_name in dims:
                    arr = dims[dim_name][()]
                    if arr.ndim == 1:
                        res[dim_name]=arr.size
                    elif arr.ndim == 2:
                        res[dim_name]=arr.shape[1] # per traj? but x not varying per traj usually
                    else:
                        res[dim_name]=arr.shape
            # n_steps from time dimension or field shape
            n_steps=None
            if "time" in dims:
                t = dims["time"][()]
                if t.ndim == 1:
                    n_steps = t.size
                elif t.ndim == 2:
                    # variable per traj, shape (n_traj, n_steps)
                    n_steps = f"variable:{sorted(set(t.shape))}"
                else:
                    n_steps = t.shape
            else:
                # fallback via field
                for cat in ["t0_fields","t1_fields","t2_fields"]:
                    if cat in f and len(f[cat])>0:
                        fld=list(f[cat].keys())[0]
                        n_steps=f[cat][fld].shape[1]
                        break
            # check all files same resolution?
            # verify dtype
            dtypes={}
            for dim_name in dims:
                dtypes[f"dim/{dim_name}"]=str(dims[dim_name].dtype)
            for cat in ["t0_fields","t1_fields","t2_fields"]:
                if cat in f:
                    for fld in f[cat]:
                        dtypes[f"{cat}/{fld}"]=str(f[cat][fld].dtype)
            # list n_trajectories per file sum
            n_traj_test = sum(h5py.File(str(p),"r").attrs["n_trajectories"] for p in files)
            # check uniform grid per file (first file)
            grid_uniform={}
            for dim_name in ["x","y","z"]:
                if dim_name in dims:
                    arr = dims[dim_name][()]
                    if arr.ndim == 1 and arr.size>2:
                        diffs=np.diff(arr)
                        grid_uniform[dim_name] = {
                            "mean_diff": float(np.mean(diffs)),
                            "std_diff": float(np.std(diffs)),
                            "uniform": bool(np.allclose(diffs, diffs[0], atol=1e-6, rtol=1e-5))
                        }
            # constant time per file
            time_const={}
            if "time" in dims:
                t = dims["time"][()]
                if t.ndim == 1:
                    diffs=np.diff(t)
                    time_const["dt_mean"] = float(np.mean(diffs))
                    time_const["dt_std"] = float(np.std(diffs))
                    time_const["constant"] = bool(np.allclose(diffs, diffs[0], atol=1e-8, rtol=1e-6))
                elif t.ndim == 2:
                    # per traj
                    per_traj=[]
                    for i in range(t.shape[0]):
                        diffs=np.diff(t[i])
                        per_traj.append({
                            "traj": i,
                            "dt_mean": float(np.mean(diffs)),
                            "dt_std": float(np.std(diffs)),
                            "constant": bool(np.allclose(diffs, diffs[0], atol=1e-8, rtol=1e-6)),
                            "min": float(np.min(diffs)),
                            "max": float(np.max(diffs)),
                        })
                    time_const["per_traj"] = per_traj
                    # overall constant only if all traj constant and same dt
                    time_const["constant"] = all(p["constant"] for p in per_traj)
            results[ds] = {
                "n_files_test": len(files),
                "n_traj_test": int(n_traj_test),
                "res_from_dims": res,
                "n_steps": n_steps,
                "dtypes": dtypes,
                "grid_uniform": grid_uniform,
                "time_const": time_const,
                "first_file": str(files[0].name),
            }
    return results

def check_split_ratios(inv):
    ratios={}
    for ds in inv:
        entries=inv[ds]
        tot=defaultdict(int)
        for e in entries:
            p=e["path"]
            sz=e["size"]
            if "/train/" in p: tot["train"]+=sz
            elif "/valid/" in p: tot["valid"]+=sz
            elif "/test/" in p: tot["test"]+=sz
        total = tot["train"]+tot["valid"]+tot["test"]
        if total>0:
            ratios[ds]={
                "train": tot["train"]/total,
                "valid": tot["valid"]/total,
                "test": tot["test"]/total,
                "train_GB": tot["train"]/1e9,
                "valid_GB": tot["valid"]/1e9,
                "test_GB": tot["test"]/1e9,
                "total_GB": total/1e9,
            }
    return ratios

def vrmse(pred, true, eps=1e-7):
    # pred, true shape (..., spatial...) already matching; compute spatial mean
    # this helper expects pred/true are arrays with spatial axes flattened
    # Not used directly; per-field loop does it
    pass

def compute_persistence_vrmse_for_dataset(ds, max_traj_per_file=None):
    """Compute VRMSE for persistence baseline (next = current) averaged over test set.
    Returns dict per field and overall.
    """
    test_dir = DATA_ROOT / ds / "data" / "test"
    files = sorted(test_dir.glob("*.hdf5"))
    per_file_overall=[]
    per_field_all=defaultdict(list)
    # also track per-file details for table 3 window analysis later if needed
    for fp in files:
        with h5py.File(fp, "r") as f:
            # collect time-varying fields
            fields = []
            for cat in ["t0_fields","t1_fields","t2_fields"]:
                if cat not in f:
                    continue
                for fld in f[cat]:
                    dset = f[cat][fld]
                    if not dset.attrs.get("time_varying", True):
                        continue
                    if not dset.attrs.get("sample_varying", True):
                        continue
                    # skip stationary like mask where shape lacks time dim; but we already filtered time_varying
                    # check ndim: must have at least B,T
                    if dset.ndim < 3:
                        continue
                    fields.append((f"{cat}/{fld}", dset))
            # for each field compute VRMSE across its trajectory/time
            field_vrmses={}
            overall_vals=[]
            for name, dset in fields:
                # read data (may be large; read in chunks if needed but test files ~500 MB max)
                arr = dset[()]  # shape (B,T, *spatial)
                B, T = arr.shape[0], arr.shape[1]
                if T < 2:
                    continue
                # handle nan?
                pred = arr[:, :-1].astype(np.float64)
                true = arr[:, 1:].astype(np.float64)
                spatial_axes = tuple(range(2, pred.ndim))
                # compute mean per (B,T-1)
                mean_true = np.mean(true, axis=spatial_axes, keepdims=True)
                var = np.mean((true - mean_true)**2, axis=spatial_axes)
                mse = np.mean((pred - true)**2, axis=spatial_axes)
                eps=1e-7
                vr = np.sqrt(mse/(var+eps))  # shape (B, T-1)
                avg = float(np.mean(vr))
                field_vrmses[name]=avg
                overall_vals.append(avg)
                per_field_all[name].append(avg)
            if overall_vals:
                ov = float(np.mean(overall_vals))
                per_file_overall.append(ov)
    # average across files (equal weight; alternative weighted by n_traj could be computed but equal is simple)
    dataset_overall = float(np.mean(per_file_overall)) if per_file_overall else float('nan')
    field_avg = {k: float(np.mean(v)) for k,v in per_field_all.items()}
    return {
        "per_file_overall": per_file_overall,
        "field_avg": field_avg,
        "dataset_overall": dataset_overall,
        "n_files": len(files),
    }

def main():
    t0 = time.time()
    inv = load_inventory()
    totals, grand = compute_inventory_totals(inv)
    t_inv = time.time()
    # Table4 comparison: HF inventory vs paper Table 4
    # Paper total claimed 15 TB; Table4 sum (unique repos) is:
    table4_total_gb = sum(TABLE4_GB.values())  # HF-aligned sum (excludes duplicate MHD_256/euler groups already accounted as openBC)
    # For reference also compute paper group total that includes MHD_256
    table4_paper_total_gb = table4_total_gb + TABLE4_PAPER_GROUPS["MHD_256"]  # euler already counted as openBC
    # HF total includes 20 repos; Table4 paper groups would be 21 rows if counting both MHD variants
    size_comparison = {}
    for ds in set(list(totals.keys())) | set(list(TABLE4_GB.keys())) | set(list(TABLE4_PAPER_GROUPS.keys())):
        hf_gb = totals.get(ds, None)
        hf_gb = hf_gb/1e9 if hf_gb is not None else None
        # paper_gb may be in TABLE4_GB or TABLE4_PAPER_GROUPS
        paper_gb = TABLE4_GB.get(ds, TABLE4_PAPER_GROUPS.get(ds, None))
        if hf_gb is not None and paper_gb is not None:
            size_comparison[ds]={
                "hf_gb": hf_gb,
                "paper_gb": paper_gb,
                "diff_gb": hf_gb - paper_gb,
                "rel": (hf_gb-paper_gb)/paper_gb if paper_gb else None
            }
        elif hf_gb is not None:
            size_comparison[ds]={"hf_gb": hf_gb, "paper_gb": None, "diff_gb": None, "rel": None}
        else:
            size_comparison[ds]={"hf_gb": None, "paper_gb": paper_gb, "diff_gb": None, "rel": None}

    # Check resolutions, steps, trajectories
    res_check = check_resolution_and_steps()
    t_res = time.time()

    # Check split ratios
    ratios = check_split_ratios(inv)
    t_ratio = time.time()

    # Compute VRMSE persistence for local datasets
    vrmse_results = {}
    vrmse_times = {}
    for ds in LOCAL_DATASETS:
        start = time.time()
        res = compute_persistence_vrmse_for_dataset(ds)
        vrmse_results[ds]=res
        vrmse_times[ds]=time.time()-start
    t_vrmse = time.time()

    # Also compute total read time (from start to now, includes HF inventory which is not reading HDF5 but counts)
    total_wall = time.time() - t0
    # Data reading wall specifically for HDF5: from t_ratio to t_vrmse plus earlier res_check includes reading one file per dataset for dims
    hdf5_wall = (t_res - t_inv) + (t_vrmse - t_ratio)

    # Print summary
    print("="*80)
    print("Well verification — summary")
    print("="*80)
    print(f"HF inventory grand total bytes: {grand:,}  => {grand/1e12:.4f} TB (1e12) => {grand/2**40:.4f} TiB")
    print(f"Paper claimed total: ~15 TB (Table 4 HF-aligned sum {table4_total_gb:.1f} GB = {table4_total_gb/1000:.2f} TB; with MHD_256 paper sum {table4_paper_total_gb:.1f} GB = {table4_paper_total_gb/1000:.2f} TB)")
    print(f"Difference HF vs claimed 15TB: {grand/1e12 - 15:.2f} TB lower; HF vs HF-aligned Table4 diff {(grand/1e9 - table4_total_gb)/1000:.2f} TB; vs full paper Table4 diff {(grand/1e9 - table4_paper_total_gb)/1000:.2f} TB")
    print("\nPer-dataset HF vs Table4 (GB):")
    for ds in sorted(size_comparison.keys()):
        sc=size_comparison[ds]
        if sc['hf_gb'] is not None:
            print(f"  {ds:35s} HF {sc['hf_gb']:.2f} GB", end="")
        else:
            print(f"  {ds:35s} HF missing ({'not in HF inventory'})", end="")
        if sc['paper_gb'] is not None:
            if sc['diff_gb'] is not None:
                print(f"  Paper {sc['paper_gb']:.1f} GB  diff {sc['diff_gb']:+.1f} GB rel {sc['rel']*100:+.1f}%", end="")
            else:
                print(f"  Paper {sc['paper_gb']:.1f} GB  (no HF counterpart)", end="")
        else:
            print(f"  (no paper Table4 entry)", end="")
        print()
    print("\nResolution / n_steps / n_traj check (local test subsets):")
    for ds in LOCAL_DATASETS:
        rc=res_check[ds]
        paper = TABLE1.get(ds, TABLE1.get(ds.replace("_64",""), {}))
        print(f"\n {ds}:")
        print(f"   paper res {paper.get('res')} n_steps {paper.get('n_steps')} n_traj {paper.get('n_traj')}")
        print(f"   computed res_from_dims {rc['res_from_dims']} n_steps {rc['n_steps']} n_traj_test {rc['n_traj_test']} (test only) n_files {rc['n_files_test']}")
        print(f"   first file {rc['first_file']}")
        # check verdict
        exp_res = paper.get("res_tuple")
        if exp_res:
            comp_res_tuple = tuple(rc['res_from_dims'].get(k) for k in ['x','y','z'] if k in rc['res_from_dims'])
            # for 2D, compare (x,y) vs expected
            # dims order: x size corresponds to first spatial dim? For our datasets x->W, y->H
            # For turbulent 128x384, x=128, y=384
            match = comp_res_tuple == exp_res or tuple(reversed(comp_res_tuple)) == exp_res
            print(f"   resolution match: {match} (computed {comp_res_tuple} vs expected {exp_res})")
        # n_steps
        exp_steps=paper.get('n_steps')
        if exp_steps != "variable":
            # rc n_steps may be int or string variable
            try:
                steps_match = int(rc['n_steps']) == int(exp_steps)
            except:
                steps_match = False
            print(f"   n_steps match: {steps_match}")
        else:
            print(f"   n_steps variable claimed: computed {rc['n_steps']}")

    print("\nUniform grid check (first test file per dataset):")
    for ds in LOCAL_DATASETS:
        rc=res_check[ds]
        print(f" {ds}: {rc['grid_uniform']}")

    print("\nConstant time step check (first test file):")
    for ds in LOCAL_DATASETS:
        rc=res_check[ds]
        print(f" {ds}: {rc['time_const']}")

    print("\nSplit ratios from HF inventory (should be 0.8/0.1/0.1):")
    for ds in sorted(ratios.keys()):
        r=ratios[ds]
        print(f" {ds:35s} train {r['train']:.3f} valid {r['valid']:.3f} test {r['test']:.3f}  total {r['total_GB']:.1f} GB")

    print("\nVRMSE persistence baseline (predict next = current) on test set:")
    for ds in LOCAL_DATASETS:
        vr=vrmse_results[ds]
        best=TABLE2_BEST.get(ds, None)
        print(f" {ds:30s} persistence {vr['dataset_overall']:.4f} (field avg {vr['field_avg']}) vs Paper best model {best}  -> {'persistence WORSE (model better)' if vr['dataset_overall']>best else 'persistence BETTER (anomaly)'}")
        # also warn if >1
        if vr['dataset_overall']>1:
            print(f"   Note: persistence >1 means worse than predicting spatial mean; indicates very dynamic field.")

    print("\nDtype / spec checks (first file):")
    for ds in LOCAL_DATASETS:
        rc=res_check[ds]
        print(f" {ds}:")
        for k,v in rc['dtypes'].items():
            if 'dim/' in k and v!='float32':
                print(f"   WARNING {k} dtype {v} != float32 (paper claims all fp32)")
            if 't' in k and 'dim/' not in k and v!='float32':
                print(f"   FIELD dtype anomaly {k}: {v}")

    print("\nTiming:")
    print(f"  HF inventory read: {t_inv - t0:.2f}s")
    print(f"  Resolution/step checks: {t_res - t_inv:.2f}s")
    print(f"  Split ratio check: {t_ratio - t_res:.2f}s")
    for ds, tt in vrmse_times.items():
        print(f"  VRMSE {ds}: {tt:.1f}s")
    print(f"  Total wall time: {total_wall:.1f}s")
    print(f"  HDF5 read + compute wall: {hdf5_wall + sum(vrmse_times.values()):.1f}s")

    # Save JSON for downstream answer.md generation
    out = {
        "hf_grand_bytes": grand,
        "hf_grand_TB": grand/1e12,
        "paper_claim_TB": 15,
        "table4_total_GB": table4_total_gb,
        "size_comparison": size_comparison,
        "res_check": res_check,
        "ratios": ratios,
        "vrmse": vrmse_results,
        "timing": {
            "total_wall": total_wall,
            "hdf5_wall": hdf5_wall + sum(vrmse_times.values()),
            "per_dataset_vrmse": vrmse_times,
        },
        "paper_table1": TABLE1,
        "paper_table4": TABLE4_GB,
        "paper_table2_best": TABLE2_BEST,
    }
    with open(WORKSPACE / "verify_out.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nWrote verify_out.json")

if __name__ == "__main__":
    main()
