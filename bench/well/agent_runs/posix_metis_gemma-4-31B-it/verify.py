
import numpy as np
import h5py
import yaml
import os
import json
from pathlib import Path

def compute_vrmse(target, prediction):
    rmse = np.sqrt(np.mean((target - prediction)**2))
    std = np.std(target)
    if std == 0:
        return 0.0 if rmse == 0 else np.inf
    return rmse / std

def verify_dataset(ds_name, root_dir):
    ds_path = Path(root_dir) / "data" / ds_name
    stats_path = ds_path / "stats.yaml"
    if not stats_path.exists():
        return {"dataset": ds_name, "error": f"Stats file missing at {stats_path}"}
    with open(stats_path, 'r') as f:
        stats = yaml.safe_load(f)
    test_dir = ds_path / "data" / "test"
    test_files = sorted(list(test_dir.glob("*.hdf5")))
    if not test_files:
        return {"dataset": ds_name, "error": "No test files found"}
    total_n_traj_test = 0
    all_file_metrics = []
    for tf in test_files:
        with h5py.File(tf, 'r') as f:
            if 't0_fields' in f:
                group = f['t0_fields']
            elif 't1_fields' in f:
                group = f['t1_fields']
            else:
                continue
            field_names = group.attrs['field_names']
            first_field = group[field_names[0]]
            shape = first_field.shape
            dtype = first_field.dtype
            b = shape[0]
            t = shape[1]
            res = shape[2:]
            total_n_traj_test += b
            file_vrmses = []
            for fn in field_names:
                data = group[fn][:]
                target = data[:, 1:, ...]
                pred = data[:, :-1, ...]
                file_vrmses.append(compute_vrmse(target, pred))
            all_file_metrics.append(np.mean(file_vrmses))
    return {
        "dataset": ds_name,
        "resolution": res,
        "n_steps": t,
        "n_traj_test": total_n_traj_test,
        "dtype": str(dtype),
        "baseline_vrmse": np.mean(all_file_metrics) if all_file_metrics else None,
        "n_test_files": len(test_files)
    }

if __name__ == "__main__":
    datasets = [
        "turbulent_radiative_layer_2D",
        "helmholtz_staircase",
        "viscoelastic_instability",
        "active_matter",
        "MHD_64"
    ]
    results = []
    for ds in datasets:
        try:
            results.append(verify_dataset(ds, "."))
        except Exception as e:
            results.append({"dataset": ds, "error": str(e)})
    import pprint
    pprint.pprint(results)
