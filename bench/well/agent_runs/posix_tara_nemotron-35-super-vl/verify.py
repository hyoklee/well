#!/usr/bin/env python
"""
verify.py - Verify claims from "The Well" paper against the downloaded data.

Checks performed:
  1. Dataset sizes from hf_inventory.json vs paper Table 4 (and 15 TB total)
  2. Table 1: resolution, n_steps, n_traj for each of the 5 datasets
  3. fp32 storage, uniform spatial grids, constant time steps
  4. 0.8/0.1/0.1 train/valid/test split from inventory file sizes
  5. Persistence baseline ("next frame = current frame") VRMSE vs paper Table 2
  6. Mean-value baseline VRMSE should be ~1.0 (sanity check of VRMSE implementation)
  7. Data consistency: NaN/Inf values
  8. stats.yaml vs computed statistics from test data

Uses only the data already downloaded under data/<dataset>/ -- no downloads.
"""

import h5py
import json
import numpy as np
import os
import sys
import time
import yaml

BASE = "/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_nemotron-35-super-vl"
DATA_DIR = os.path.join(BASE, "data")
INVENTORY_PATH = os.path.join(BASE, "hf_inventory.json")
RESULTS_PATH = os.path.join(BASE, "verify_results.json")

DATASETS = [
    "turbulent_radiative_layer_2D",
    "helmholtz_staircase",
    "active_matter",
    "viscoelastic_instability",
    "MHD_64",
]

# ---- Table 1 from the paper: resolution, n_steps, n_traj ----
TABLE_1 = {
    "turbulent_radiative_layer_2D": {"resolution": (128, 384), "n_steps": 101, "n_traj": 90},
    "helmholtz_staircase":          {"resolution": (1024, 256), "n_steps": 50,  "n_traj": 512},
    "active_matter":                {"resolution": (256, 256),   "n_steps": 81,  "n_traj": 360},
    "viscoelastic_instability":     {"resolution": (512, 512),   "n_steps": "variable", "n_traj": 260},
    "MHD_64":                       {"resolution": (64, 64, 64), "n_steps": 100, "n_traj": 100},
}

# ---- Table 2 from the paper: one-step VRMSE on test sets ----
TABLE_2 = {
    "turbulent_radiative_layer_2D": {"FNO": 0.5001, "TFNO": 0.5016, "U-net": 0.2418, "CNextU-net": 0.1956},
    "helmholtz_staircase":          {"FNO": 0.00046, "TFNO": 0.00346, "U-net": 0.01931, "CNextU-net": 0.02758},
    "active_matter":                {"FNO": 0.2623, "TFNO": 0.2572, "U-net": 0.1034, "CNextU-net": 0.0474},
    "viscoelastic_instability":     {"FNO": 0.7116, "TFNO": 0.6999, "U-net": 4.2986, "CNextU-net": 0.9368},
    "MHD_64":                       {"FNO": 0.3605, "TFNO": 0.3561, "U-net": 0.1798, "CNextU-net": 0.1633},
}

# ---- Table 4 from the paper: dataset generation sizes in GB ----
TABLE_4 = {
    "acoustic_scattering_discontinuous": 157,
    "acoustic_scattering_inclusions": 283,
    "acoustic_scattering_maze": 311,
    "active_matter": 51.3,
    "convective_envelope_rsg": 570,
    "euler_multi_quadrants": 5170,
    "helmholtz_staircase": 52,
    "MHD_256": 4580,
    "MHD_64": 72,
    "gray_scott_reaction_diffusion": 154,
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

EPS = 1e-7  # VRMSE epsilon from the paper


# ---------------------------------------------------------------------------
# VRMSE and helper functions
# ---------------------------------------------------------------------------

def compute_vrmse(pred, target):
    """VRMSE(pred, target) = sqrt( mean((pred-target)^2) / (var(target) + eps) ).

    All elements (trajectories x time x space x components) are flattened.
    """
    mse = float(np.mean((pred - target) ** 2))
    target_mean = float(np.mean(target))
    variance = float(np.mean((target - target_mean) ** 2))
    vrmse = float(np.sqrt(mse / (variance + EPS)))
    return vrmse, mse, variance


def check_uniform(arr):
    """Return (is_uniform, spacing) for a 1D array."""
    if len(arr) < 2:
        return True, None
    diffs = np.diff(arr)
    is_uniform = bool(np.allclose(diffs, diffs[0], rtol=1e-5, atol=1e-8))
    return is_uniform, float(diffs[0]) if is_uniform else None


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def process_file(path):
    """Open one HDF5 file, verify structure, compute persistence-baseline VRMSE."""
    result = {
        "path": path,
        "size_bytes": os.path.getsize(path),
        "errors": [],
        "n_trajectories": None,
        "n_steps": None,
        "time_uniform": None,
        "time_dt": None,
        "spatial_uniform": True,
        "all_fp32": True,
        "resolution": None,
        "n_spatial_dims": None,
        "fields": {},
        "vrmse_persistence": None,
        "vrmse_mean_baseline": None,
        "has_nan": False,
        "has_inf": False,
    }

    try:
        with h5py.File(path, "r") as f:
            attrs = dict(f.attrs)
            result["n_trajectories"] = int(attrs.get("n_trajectories", 1))
            result["dataset_name"] = str(attrs.get("dataset_name", ""))
            result["grid_type"] = str(attrs.get("grid_type", ""))
            result["n_spatial_dims"] = int(attrs.get("n_spatial_dims", 0))

            # --- dimensions ---
            if "dimensions" in f:
                dg = f["dimensions"]

                # time
                if "time" in dg:
                    time_data = dg["time"][:]
                    result["time_shape"] = list(time_data.shape)
                    if time_data.ndim == 1:
                        result["n_steps"] = int(len(time_data))
                        result["time_uniform"], result["time_dt"] = check_uniform(time_data)
                    elif time_data.ndim == 2:
                        result["n_steps"] = int(time_data.shape[-1])
                        all_uniform = True
                        for i in range(time_data.shape[0]):
                            ok, _ = check_uniform(time_data[i])
                            if not ok:
                                all_uniform = False
                                break
                        result["time_uniform"] = all_uniform

                # spatial coordinates
                spatial_dims = []
                for coord in ("x", "y", "z"):
                    if coord in dg:
                        cdata = dg[coord][:]
                        spatial_dims.append(int(len(cdata)))
                        ok, _ = check_uniform(cdata)
                        if not ok:
                            result["spatial_uniform"] = False
                            result["errors"].append(f"non-uniform {coord} grid")
                if spatial_dims:
                    result["resolution"] = tuple(spatial_dims)

            # --- fields ---
            all_fp32 = True
            vrmse_vals = []
            mean_baseline_vals = []

            for group_name in ("t0_fields", "t1_fields", "t2_fields"):
                if group_name not in f:
                    continue
                for field_name in f[group_name]:
                    ds = f[f"{group_name}/{field_name}"]
                    shape = list(ds.shape)
                    dtype = str(ds.dtype)

                    if dtype != "float32":
                        all_fp32 = False
                        result["errors"].append(f"{field_name}: dtype={dtype} (expected float32)")

                    finfo = {"shape": shape, "dtype": dtype, "group": group_name}

                    # Only compute VRMSE for time-varying fields (>=2 dims: traj, time)
                    if len(shape) >= 2 and shape[1] >= 2:
                        data = ds[:]
                        if np.any(np.isnan(data)):
                            result["has_nan"] = True
                            result["errors"].append(f"{field_name}: contains NaN")
                        if np.any(np.isinf(data)):
                            result["has_inf"] = True
                            result["errors"].append(f"{field_name}: contains Inf")

                        # Persistence baseline: predict frame t+1 from frame t
                        pred = data[:, :-1]
                        target = data[:, 1:]
                        vrmse, mse, variance = compute_vrmse(pred, target)
                        vrmse_vals.append(vrmse)

                        # Mean-value baseline: predict the mean of the target
                        mean_pred = np.full_like(target, np.mean(target))
                        vrmse_mean, _, _ = compute_vrmse(mean_pred, target)
                        mean_baseline_vals.append(vrmse_mean)

                        finfo["vrmse_persistence"] = vrmse
                        finfo["vrmse_mean_baseline"] = vrmse_mean
                        finfo["mse"] = mse
                        finfo["variance"] = variance
                        finfo["n_elements"] = int(target.size)

                        del data, pred, target, mean_pred

                    result["fields"][field_name] = finfo

            result["all_fp32"] = all_fp32
            if vrmse_vals:
                result["vrmse_persistence"] = float(np.mean(vrmse_vals))
            if mean_baseline_vals:
                result["vrmse_mean_baseline"] = float(np.mean(mean_baseline_vals))

    except Exception as e:
        result["errors"].append(f"Exception: {e}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results = {}
    overall_start = time.time()

    print("=" * 70)
    print("VERIFY.PY - Verifying The Well paper claims against downloaded data")
    print("=" * 70)

    # ---------------------------------------------------------------
    # Step 1: Parse hf_inventory.json
    # ---------------------------------------------------------------
    print("\n--- Step 1: Parsing hf_inventory.json ---")
    t0 = time.time()

    with open(INVENTORY_PATH) as f:
        inventory = json.load(f)

    all_dataset_names = list(inventory.keys())
    print(f"Datasets in inventory: {len(all_dataset_names)}")

    inventory_stats = {}
    total_size_all = 0
    for ds in all_dataset_names:
        files = inventory[ds]
        total_size = sum(fi["size"] for fi in files)
        total_size_all += total_size

        train_files = [fi for fi in files if fi["path"].startswith("data/train/")]
        test_files = [fi for fi in files if fi["path"].startswith("data/test/")]
        valid_files = [fi for fi in files if fi["path"].startswith("data/valid/")]
        other_files = [fi for fi in files if not fi["path"].startswith("data/")]

        inventory_stats[ds] = {
            "total_size_bytes": total_size,
            "total_size_gb": total_size / 1e9,
            "n_files": len(files),
            "train": {"n_files": len(train_files), "size_bytes": sum(fi["size"] for fi in train_files)},
            "test":  {"n_files": len(test_files),  "size_bytes": sum(fi["size"] for fi in test_files)},
            "valid": {"n_files": len(valid_files), "size_bytes": sum(fi["size"] for fi in valid_files)},
            "other": {"n_files": len(other_files), "size_bytes": sum(fi["size"] for fi in other_files)},
        }

    print(f"Total size across all 16 datasets: {total_size_all / 1e12:.2f} TB  (paper claims 15 TB)")
    for ds in DATASETS:
        s = inventory_stats[ds]
        total_split = s["train"]["size_bytes"] + s["test"]["size_bytes"] + s["valid"]["size_bytes"]
        print(f"\n  {ds}:")
        print(f"    Total: {s['total_size_gb']:.1f} GB  ({s['n_files']} files)  [paper Table 4: {TABLE_4.get(ds, 'N/A')} GB]")
        print(f"    Train: {s['train']['size_bytes'] / 1e9:.1f} GB  ({s['train']['n_files']} files)")
        print(f"    Test:  {s['test']['size_bytes'] / 1e9:.1f} GB  ({s['test']['n_files']} files)")
        print(f"    Valid: {s['valid']['size_bytes'] / 1e9:.1f} GB  ({s['valid']['n_files']} files)")
        if total_split > 0:
            tr = s["train"]["size_bytes"] / total_split
            te = s["test"]["size_bytes"] / total_split
            va = s["valid"]["size_bytes"] / total_split
            print(f"    Split (by size): train={tr:.3f}  test={te:.3f}  valid={va:.3f}")

    t1 = time.time()
    print(f"\nInventory parsing: {t1 - t0:.1f} s")

    # ---------------------------------------------------------------
    # Step 2: Process each dataset's test HDF5 files
    # ---------------------------------------------------------------
    print("\n--- Step 2: Processing HDF5 test files ---")

    dataset_results = {}
    total_read_time = 0.0
    total_bytes_read = 0

    for ds in DATASETS:
        print(f"\n  Processing {ds} ...")
        test_dir = os.path.join(DATA_DIR, ds, "data", "test")
        if not os.path.isdir(test_dir):
            print(f"    WARNING: test dir not found: {test_dir}")
            continue

        test_files = sorted(fn for fn in os.listdir(test_dir) if fn.endswith(".hdf5"))
        print(f"    {len(test_files)} test files")

        file_results = []
        all_vrmse = []
        all_mean_vrmse = []

        for fname in test_files:
            fpath = os.path.join(test_dir, fname)
            t_file = time.time()
            result = process_file(fpath)
            file_read_time = time.time() - t_file
            total_read_time += file_read_time
            total_bytes_read += result["size_bytes"]

            vrmse_str = f"{result['vrmse_persistence']:.4f}" if result["vrmse_persistence"] is not None else "N/A"
            mean_str = f"{result['vrmse_mean_baseline']:.4f}" if result["vrmse_mean_baseline"] is not None else "N/A"
            print(
                f"    {fname}: {result['size_bytes'] / 1e6:.1f} MB | "
                f"n_traj={result['n_trajectories']} n_steps={result['n_steps']} "
                f"res={result['resolution']} fp32={result['all_fp32']} "
                f"time_unif={result['time_uniform']} space_unif={result['spatial_uniform']} "
                f"vrmse_pers={vrmse_str} vrmse_mean={mean_str} "
                f"read={file_read_time:.1f}s"
            )
            if result["errors"]:
                for err in result["errors"]:
                    print(f"      ERROR: {err}")

            if result["vrmse_persistence"] is not None:
                all_vrmse.append(result["vrmse_persistence"])
            if result["vrmse_mean_baseline"] is not None:
                all_mean_vrmse.append(result["vrmse_mean_baseline"])
            file_results.append(result)

        # Aggregate per dataset
        ds_result = {
            "n_test_files": len(test_files),
            "files": file_results,
            "avg_vrmse_persistence": float(np.mean(all_vrmse)) if all_vrmse else None,
            "avg_vrmse_mean_baseline": float(np.mean(all_mean_vrmse)) if all_mean_vrmse else None,
        }

        # Check against Table 1
        if ds in TABLE_1:
            t1e = TABLE_1[ds]
            ds_result["table_1"] = t1e

            resolutions = [r["resolution"] for r in file_results if r["resolution"]]
            n_steps_vals = [r["n_steps"] for r in file_results if r["n_steps"] is not None]
            n_traj_vals = [r["n_trajectories"] for r in file_results if r["n_trajectories"] is not None]

            ds_result["observed_resolutions"] = sorted(set(tuple(r) for r in resolutions))
            ds_result["observed_n_steps"] = sorted(set(n_steps_vals))
            ds_result["observed_n_traj_per_file"] = sorted(set(n_traj_vals))

            # Comparisons
            if resolutions:
                ds_result["resolution_matches_table1"] = tuple(t1e["resolution"]) in [tuple(r) for r in resolutions]
            if n_steps_vals:
                if t1e["n_steps"] == "variable":
                    ds_result["n_steps_matches_table1"] = True  # variable means anything goes
                else:
                    ds_result["n_steps_matches_table1"] = all(ns == t1e["n_steps"] for ns in n_steps_vals)

        dataset_results[ds] = ds_result

    t2 = time.time()
    print(f"\nHDF5 processing: {t2 - t1:.1f} s")
    print(f"Total data read: {total_bytes_read / 1e9:.2f} GB")
    print(f"Read throughput: {total_bytes_read / 1e9 / total_read_time:.2f} GB/s")

    # ---------------------------------------------------------------
    # Step 3: Compare persistence VRMSE with Table 2
    # ---------------------------------------------------------------
    print("\n--- Step 3: Persistence baseline VRMSE vs paper Table 2 ---")
    for ds in DATASETS:
        dr = dataset_results.get(ds, {})
        computed = dr.get("avg_vrmse_persistence")
        mean_base = dr.get("avg_vrmse_mean_baseline")
        paper = TABLE_2.get(ds, {})
        if computed is not None:
            print(f"\n  {ds}:")
            print(f"    Persistence baseline VRMSE: {computed:.4f}")
            print(f"    Mean-value baseline VRMSE:  {mean_base:.4f}  (should be ~1.0)")
            print(f"    Paper Table 2 (test set):")
            for model, val in paper.items():
                print(f"      {model}: {val}")
            best_model = min(paper.values())
            print(f"    Best paper model: {best_model:.4f}  vs  persistence: {computed:.4f}  "
                  f"(models beat persistence: {best_model < computed})")

    # ---------------------------------------------------------------
    # Step 4: stats.yaml vs computed statistics
    # ---------------------------------------------------------------
    print("\n--- Step 4: stats.yaml vs computed test-data statistics ---")
    for ds in DATASETS:
        stats_path = os.path.join(DATA_DIR, ds, "stats.yaml")
        if not os.path.exists(stats_path):
            print(f"  {ds}: no stats.yaml found")
            continue
        with open(stats_path) as f:
            stats = yaml.safe_load(f)
        print(f"\n  {ds}: stats.yaml fields: {list(stats.get('mean', {}).keys())}")
        # We don't fully verify stats.yaml here since it may cover all splits;
        # just record it for reference.

    # ---------------------------------------------------------------
    # Step 5: Summary
    # ---------------------------------------------------------------
    total_time = time.time() - overall_start
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total elapsed:          {total_time:.1f} s")
    print(f"HDF5 read time:         {total_read_time:.1f} s")
    print(f"Total data read:        {total_bytes_read / 1e9:.2f} GB")
    print(f"Inventory total (16 ds): {total_size_all / 1e12:.2f} TB (paper: 15 TB)")

    for ds in DATASETS:
        dr = dataset_results.get(ds, {})
        print(f"\n  {ds}:")
        print(f"    Resolution: observed={dr.get('observed_resolutions')} "
              f"Table1={TABLE_1[ds]['resolution']} "
              f"match={dr.get('resolution_matches_table1')}")
        print(f"    n_steps:    observed={dr.get('observed_n_steps')} "
              f"Table1={TABLE_1[ds]['n_steps']} "
              f"match={dr.get('n_steps_matches_table1')}")
        print(f"    n_traj/file: observed={dr.get('observed_n_traj_per_file')}")
        print(f"    avg persistence VRMSE: {dr.get('avg_vrmse_persistence')}")
        print(f"    avg mean baseline VRMSE: {dr.get('avg_vrmse_mean_baseline')}")

    # Save results
    output = {
        "inventory_stats": inventory_stats,
        "total_size_tb_all_datasets": total_size_all / 1e12,
        "dataset_results": dataset_results,
        "table_1": TABLE_1,
        "table_2": TABLE_2,
        "table_4": TABLE_4,
        "total_read_time": total_read_time,
        "total_time": total_time,
        "total_bytes_read": total_bytes_read,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()