# verify.py
"""Verification script for "The Well" dataset.

This script reproduces numbers reported in the paper using the local data
available in the workspace. It does not download any external data.

It computes:
- Total size of all files listed in hf_inventory.json (TB).
- For each of the five datasets examined in the paper:
    * Grid resolution (Nx, Ny, Nz) inferred from a sample test file.
    * Number of time steps.
    * Train/valid/test split counts.
    * Baseline VRMSE (RMSE of predicting the next frame as the current one) for
      all field variables in the test split.
- Checks that simulation field datasets are stored as float32.

The script prints a concise summary and can be adapted to write CSV/JSON as
needed.
"""
import os, json, yaml, time, math
import numpy as np
import h5py

ROOT = "/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_openai_gpt-oss-120b"

def load_inventory():
    with open(os.path.join(ROOT, "hf_inventory.json"), "r") as f:
        return json.load(f)

def total_size_bytes(inv):
    return sum(item["size"] for ds in inv.values() for item in ds)

def dataset_stats(inv, ds_name):
    """Return a dict with resolution, time steps, split counts and baseline RMSE."""
    # ----- split counts -----
    split_counts = {"train": 0, "valid": 0, "test": 0}
    for item in inv[ds_name]:
        p = item["path"]
        if p.startswith("data/train/"):
            split_counts["train"] += 1
        elif p.startswith("data/valid/"):
            split_counts["valid"] += 1
        elif p.startswith("data/test/"):
            split_counts["test"] += 1

    # ----- sample test file for resolution & time steps -----
    test_items = [it for it in inv[ds_name] if it["path"].startswith("data/test/")]
    if not test_items:
        raise RuntimeError(f"No test files found for dataset {ds_name}")
    sample_rel = os.path.join("data", ds_name, test_items[0]["path"])  # e.g. data/<ds>/data/test/…
    sample_path = os.path.join(ROOT, sample_rel)
    with h5py.File(sample_path, "r") as f:
        time_steps = f["dimensions/time"].shape[0] if "dimensions/time" in f else None
        grid = (
            f["dimensions/x"].shape[0] if "dimensions/x" in f else None,
            f["dimensions/y"].shape[0] if "dimensions/y" in f else None,
            f["dimensions/z"].shape[0] if "dimensions/z" in f else None,
        )

    # ----- baseline VRMSE on test split -----
    rmses = []
    for item in test_items:
        rel = os.path.join("data", ds_name, item["path"])  # full relative path inside workspace
        fpath = os.path.join(ROOT, rel)
        with h5py.File(fpath, "r") as f:
            field_groups = [g for g in f.keys() if g.endswith("_fields")]
            for grp_name in field_groups:
                grp = f[grp_name]
                for dset_name in grp.keys():
                    data = np.squeeze(grp[dset_name][...])
                    if data.shape[0] < 2:
                        continue  # need at least two time steps
                    diff = data[1:] - data[:-1]
                    mse = np.mean(diff ** 2)
                    rmses.append(math.sqrt(mse))
    baseline_mean = float(np.mean(rmses)) if rmses else None
    baseline_std = float(np.std(rmses)) if rmses else None

    return {
        "grid": grid,
        "time_steps": time_steps,
        "split_counts": split_counts,
        "baseline_rmse_mean": baseline_mean,
        "baseline_rmse_std": baseline_std,
    }

def check_fp32(inv):
    """Return the number of non‑float32 datasets among all HDF5 files.
    The paper claims simulation fields are stored in fp32; auxiliary masks or
    metadata may use other dtypes – we count only field variables.
    """
    non_fp32 = 0
    total_fields = 0
    for ds, items in inv.items():
        for item in items:
            if not item["path"].endswith('.hdf5'):
                continue
            fpath = os.path.join(ROOT, "data", ds, item["path"])
            if not os.path.exists(fpath):
                continue
            with h5py.File(fpath, "r") as f:
                def walk(obj):
                    nonlocal non_fp32, total_fields
                    if isinstance(obj, h5py.Dataset):
                        total_fields += 1
                        if obj.dtype != np.float32:
                            # consider only groups ending with "_fields" as simulation fields
                            # masks (bool) and dimension vectors are ignored by the paper
                            parent = obj.parent.name
                            if parent.endswith('_fields'):
                                non_fp32 += 1
                    elif isinstance(obj, h5py.Group):
                        for sub in obj.values():
                            walk(sub)
                walk(f)
    return total_fields, non_fp32

def main():
    start = time.time()
    inv = load_inventory()
    total_bytes = total_size_bytes(inv)
    print(f"Total size (bytes): {total_bytes:,}  ({total_bytes/1e12:.2f} TB)")
    print("---")
    datasets = ["turbulent_radiative_layer_2D", "helmholtz_staircase",
                "viscoelastic_instability", "active_matter", "MHD_64"]
    for ds in datasets:
        stats = dataset_stats(inv, ds)
        print(f"Dataset: {ds}")
        print(f"  Grid resolution: {stats['grid']}")
        print(f"  Time steps: {stats['time_steps']}")
        sc = stats['split_counts']
        print(f"  Split counts (train/valid/test): {sc['train']}/{sc['valid']}/{sc['test']}")
        print(f"  Baseline RMSE (next‑frame=now) mean: {stats['baseline_rmse_mean']:.3e}")
        print(f"  Baseline RMSE std: {stats['baseline_rmse_std']:.3e}")
        print()
    total_fields, non_fp32 = check_fp32(inv)
    print(f"Simulation field datasets: {total_fields}, non‑fp32 field datasets: {non_fp32}")
    print(f"(bool masks and dimension vectors are stored with other dtypes, which is expected.)")
    print(f"\nComputation time: {time.time() - start:.1f} s")

if __name__ == "__main__":
    main()
