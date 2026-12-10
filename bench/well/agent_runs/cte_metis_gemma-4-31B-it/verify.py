
import json
import numpy as np
import yaml
import os

# Mocking cte_read for standalone execution or ensuring it can be imported
try:
    import cte_read as cr
except ImportError:
    print("Error: cte_read.py not found in path.")
    exit(1)

def compute_vrmse(target, prediction):
    std = np.std(target)
    if std == 0:
        return np.nan
    rmse = np.sqrt(np.mean((target - prediction)**2))
    return rmse / std

def verify_dataset_metrics(ds_name):
    manifest = cr.manifest([ds_name])
    hdf5_files = [m for m in manifest if m["path"].endswith(".hdf5")]
    if not hdf5_files:
        return None
    
    sample_file = hdf5_files[0]["path"].split("/")[-1]
    all_tags = cr.datasets(ds_name, sample_file)
    
    # Persistence baseline: predict t+1 using t
    # Use t1_fields if available, else t0_fields
    t1_fields = [t for t in all_tags if "t1_fields" in t]
    if not t1_fields:
        t1_fields = [t for t in all_tags if "t0_fields" in t]
    
    vrmses = []
    for field_tag in t1_fields:
        data = cr.read_array(field_tag)
        if data.ndim < 2:
            continue
        target = data[:, 1:]
        prediction = data[:, :-1]
        vrmse = compute_vrmse(target, prediction)
        if not np.isnan(vrmse):
            vrmses.append(float(vrmse))
    
    return np.mean(vrmses) if vrmses else None

def verify_inventory():
    with open("hf_inventory.json", "r") as f:
        inventory = json.load(f)
    
    total_bytes = 0
    dataset_stats = {}
    for dataset, files in inventory.items():
        ds_bytes = sum(f["size"] for f in files)
        total_bytes += ds_bytes
        
        train_files = [f for f in files if "data/train/" in f["path"]]
        valid_files = [f for f in files if "data/valid/" in f["path"]]
        test_files = [f for f in files if "data/test/" in f["path"]]
        
        dataset_stats[dataset] = {
            "size_gb": ds_bytes / (1024**3),
            "n_train": len(train_files),
            "n_valid": len(valid_files),
            "n_test": len(test_files),
        }
    return total_bytes / (1024**4), dataset_stats

if __name__ == "__main__":
    # 1. Inventory
    total_tb, ds_stats = verify_inventory()
    print(f"Total Size: {total_tb:.2f} TB")
    
    # 2. Data Metrics
    CHECK_DATASETS = ["turbulent_radiative_layer_2D", "helmholtz_staircase", 
                      "viscoelastic_instability", "active_matter", "MHD_64"]
    for ds in CHECK_DATASETS:
        vrmse = verify_dataset_metrics(ds)
        print(f"{ds} persistence VRMSE: {vrmse}")
