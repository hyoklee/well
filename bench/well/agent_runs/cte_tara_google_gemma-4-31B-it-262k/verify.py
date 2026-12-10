
import os
import json
import numpy as np
import yaml
import time
import cte_read as cr

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def compute_vrmse(y_true, y_pred):
    std = np.std(y_true)
    if std == 0:
        return 0.0 if np.allclose(y_true, y_pred) else float('inf')
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    return rmse / std

def verify():
    start_time = time.time()
    results = {}
    
    with open("hf_inventory.json", "r") as f:
        inventory = json.load(f)
    
    total_bytes = 0
    for dataset, files in inventory.items():
        for file in files:
            total_bytes += file["size"]
    
    total_tb = total_bytes / (1024**4)
    results["total_size_tb"] = total_tb
    results["num_datasets"] = len(inventory)

    ingested_datasets = ["turbulent_radiative_layer_2D", "helmholtz_staircase", 
                         "viscoelastic_instability", "active_matter", "MHD_64"]
    
    dataset_verifications = {}
    
    for ds in ingested_datasets:
        ds_res = {}
        stats_bytes = cr.read_file(ds, "stats.yaml")
        if stats_bytes:
            try:
                stats = yaml.safe_load(stats_bytes)
                ds_res["stats"] = stats
            except Exception as e:
                ds_res["stats_error"] = str(e)
        
        manifest = cr.manifest([ds])
        hdf5_files = [m for m in manifest if m["path"].endswith(".hdf5")]
        
        if hdf5_files:
            sample_file = hdf5_files[0]["path"].split("/")[-1]
            attrs = cr.attributes(cr.file_tag(ds, sample_file))
            ds_res["n_trajectories"] = attrs.get("n_trajectories")
            ds_res["grid_type"] = attrs.get("grid_type")
            
            fields = cr.datasets(ds, sample_file)
            t1_fields = [f for f in fields if "t1_fields/" in f]
            if t1_fields:
                tag = t1_fields[0]
                dtype, shape = cr.shape(tag)
                ds_res["dtype"] = dtype
                ds_res["n_steps"] = shape[1]
                ds_res["resolution"] = shape[2:]
                
                data = cr.read_array(tag)
                y_true = data[:, 1:, ...]
                y_pred = data[:, :-1, ...]
                ds_res["persistence_vrmse"] = compute_vrmse(y_true, y_pred)

        dataset_verifications[ds] = ds_res

    results["datasets"] = dataset_verifications
    results["elapsed_time"] = time.time() - start_time
    return results

if __name__ == "__main__":
    res = verify()
    print(json.dumps(res, indent=2, cls=NumpyEncoder))
