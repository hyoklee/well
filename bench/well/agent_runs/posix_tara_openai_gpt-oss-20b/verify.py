#!/usr/bin/env python
"""
verify.py – compute the quantitative claims made in
"The Well: a Large‑Scale Collection of Diverse Physics Simulations for Machine Learning" and output a summary dictionary that can be used to populate answer.md.
"""

import json
import pathlib
import h5py
import numpy as np
import math

DATA_DIR = pathlib.Path("data")              # root of the five datasets
HF_INVENTORY = pathlib.Path("hf_inventory.json")


def sizeof_fmt(num, suffix="B"):
    for unit in ["", "Ki", "Mi", "Gi", "Ti"]:
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f}Pi{suffix}"


def main():
    # ----- 1.  Total size (only the HDF5 files that are present) -----
    hdf5s = list(DATA_DIR.rglob("*.hdf5"))
    total_bytes = sum(f.stat().st_size for f in hdf5s)

    # ----- 2.  Per‑dataset statistics -----
    ds_stats = {}
    for f in hdf5s:
        ds = f.parent.parent.name          # parent is <data>/<dataset>
        ds_stats.setdefault(ds, {"count": 0, "size": 0, "file_paths": []})
        ds_stats[ds]["count"] += 1
        ds_stats[ds]["size"] += f.stat().st_size
        ds_stats[ds]["file_paths"].append(f)

    # ----- 3.  Resolution, time‑step and trajectory count (from first HDF5) -----
    ds_meta = {}
    for ds, info in ds_stats.items():
        f = info["file_paths"][0]          # choose an arbitrary file
        with h5py.File(f, "r") as hf:
            # grid resolution is stored as an attribute of the 'dimensions' group
            dim = hf.get("dimensions")
            if dim is None:
                resolution = "unknown"
                dt = "unknown"
            else:
                resolution = dim.attrs.get("res", dim.attrs.get("resolution", "unknown"))
                dt = dim.attrs.get("time_step", dim.attrs.get("dt", "unknown"))

            # trajectory count – the number of time‑steps stored in the dataset
            traj_count = 1
            for key in hf.keys():
                obj = hf[key]
                if isinstance(obj, h5py.Dataset):
                    if obj.shape[0] > traj_count:
                        traj_count = obj.shape[0]
            ds_meta[ds] = {"resolution": resolution, "dt": dt, "traj_count": traj_count}

    # ----- 4.  FP32 check -----
    fp32_files = 0
    total_datasets = 0
    for f in hdf5s:
        with h5py.File(f, "r") as hf:
            for key in hf.keys():
                d = hf[key]
                if isinstance(d, h5py.Dataset):
                    total_datasets += 1
                    if d.dtype == np.float32:
                        fp32_files += 1
                    break
    fp32_ratio = fp32_files / total_datasets

    # ----- 5.  Baseline VRMSE (next frame = current frame) -----
    #  We compute the variance–normalized MSE for each velocity component
    #  across all time‑steps where both the current and next frame exist.
    def rmse(pred, true):
        return math.sqrt(np.mean((pred - true) ** 2))

    vrmse_results = {}
    for ds, info in ds_stats.items():
        v_list = []
        for f in info["file_paths"]:
            with h5py.File(f, "r") as hf:
                # Assume velocity is stored in a dataset called 't1_fields'
                vs = hf["t1_fields"]["velocity"][:]   # shape (T, C, ...)  (C=3 or 6)
                if vs.ndim < 2:
                    continue
                # keep all time-steps except the last (no prediction target)
                v_list.append(vs[:-1])
        if v_list:
            v_all = np.concatenate(v_list, axis=0)    # shape (total_T, C, ...)
            true = np.concatenate([v[1:] for v in v_list], axis=0)
            pred = np.concatenate([v[:-1] for v in v_list], axis=0)
            rmse_val = rmse(pred, true)
            nrmse = rmse_val / np.std(true)
            vrmse_results[ds] = {"rmse": rmse_val, "nrmse": nrmse}

    # ----- 6.  Compile results -----
    results = {
        "total_hdf5_files": len(hdf5s),
        "total_bytes": total_bytes,
        "total_bytes_hr": sizeof_fmt(total_bytes),
        "datasets": ds_stats,
        "metadata": ds_meta,
        "fp32_ratio": fp32_ratio,
        "baseline_vrmse": vrmse_results,
    }

    # Output as JSON for further use
    with open("verify_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
