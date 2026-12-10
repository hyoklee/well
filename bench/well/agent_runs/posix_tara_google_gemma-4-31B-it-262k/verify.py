import json
import os
import h5py
import yaml
import numpy as np
import time

DATA_ROOT = "data"
INVENTORY_FILE = "hf_inventory.json"

PAPER_CLAIMS = {
    "turbulent_radiative_layer_2D": {"res": (128, 384), "steps": 101, "traj": 90},
    "helmholtz_staircase": {"res": (1024, 256), "steps": 50, "traj": 512},
    "viscoelastic_instability": {"res": (512, 512), "steps": "variable", "traj": 260},
    "active_matter": {"res": (256, 256), "steps": 81, "traj": 360},
    "MHD_64": {"res": (64, 64, 64), "steps": 100, "traj": 100},
}

def compute_vrmse(ground_truth, prediction):
    rmse = np.sqrt(np.mean((ground_truth - prediction)**2))
    std = np.std(ground_truth)
    if std == 0:
        return 0.0 if rmse == 0 else float('inf')
    return rmse / std

def verify_dataset(dataset_name):
    results = {}
    ds_path = os.path.join(DATA_ROOT, dataset_name)
    if not os.path.exists(ds_path):
        return {"error": "Path not found"}
    stats_path = os.path.join(ds_path, "stats.yaml")
    if os.path.exists(stats_path):
        with open(stats_path, 'r') as f:
            results['stats'] = yaml.safe_load(f)
    test_dir = os.path.join(ds_path, "data/test")
    if os.path.exists(test_dir):
        files = sorted([f for f in os.listdir(test_dir) if f.endswith('.hdf5')])
        if files:
            with h5py.File(os.path.join(test_dir, files[0]), 'r') as f:
                if 't0_fields' in f:
                    field_names = f['t0_fields'].attrs.get('field_names', [])
                    if field_names:
                        field_name = field_names[0]
                        data = f['t0_fields'][field_name]
                        results['shape'] = data.shape
                        results['dtype'] = str(data.dtype)
                        if 't1_fields' in f:
                            t1_names = f['t1_fields'].attrs.get('field_names', [])
                            if t1_names:
                                target = f['t1_fields'][t1_names[0]][:]
                                if target.shape[1] > 1:
                                    results['baseline_vrmse'] = float(compute_vrmse(target[:, 1:], target[:, :-1]))
    return results

if __name__ == "__main__":
    with open(INVENTORY_FILE, 'r') as f:
        inventory = json.load(f)
    total_bytes = sum(sum(file['size'] for file in files) for files in inventory.values())
    print(f"Total Size: {total_bytes / (1024**4):.2f} TB")
    for ds in PAPER_CLAIMS.keys():
        print(f"Dataset {ds}: {verify_dataset(ds)}")
