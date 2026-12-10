import sys, json, os

# Add current directory for cte_read import
sys.path.append('.')
import cte_read as cr
import numpy as np

def get_manifest():
    return cr.manifest()

def aggregate_dataset(dataset_name):
    man = get_manifest()
    entries = [m for m in man if m['path'].startswith(f"{dataset_name}/")]
    total_size = sum(e['size'] for e in entries)
    file_paths = [e['path'] for e in entries if e['path'].endswith('.hdf5')]
    # assume each hdf5 file holds one trajectory
    n_traj = len(file_paths)
    # read first file for resolution and steps
    if file_paths:
        first = file_paths[0]
        # dimensions
        dim_x = cr.shape(cr.file_tag(dataset_name, os.path.basename(first), 'dimensions/x'))[1]
        dim_y = cr.shape(cr.file_tag(dataset_name, os.path.basename(first), 'dimensions/y'))[1]
        # try z if exists
        try:
            dim_z = cr.shape(cr.file_tag(dataset_name, os.path.basename(first), 'dimensions/z'))[1]
        except Exception:
            dim_z = None
        n_steps = cr.shape(cr.file_tag(dataset_name, os.path.basename(first), 'dimensions/time'))[1]
    else:
        dim_x = dim_y = dim_z = n_steps = None
    # compute naive VRMSE across all files and fields
    vrmse_vals = []
    for p in file_paths:
        # list fields
        datasets = cr.datasets(dataset_name, os.path.basename(p))
        # pick fields under t0_fields and t1_fields
        fields = [d for d in datasets if '/t0_fields/' in d or '/t1_fields/' in d]
        # group by variable name
        var_names = set(d.split('/')[-1] for d in fields)
        for var in var_names:
            # attempt to read both t0 and t1 for the same variable; skip if not present
            try:
                tag0 = cr.file_tag(dataset_name, os.path.basename(p), f"t0_fields/{var}")
                arr0 = cr.read_array(tag0)
            except Exception:
                continue
            try:
                tag1 = cr.file_tag(dataset_name, os.path.basename(p), f"t1_fields/{var}")
                arr1 = cr.read_array(tag1)
            except Exception:
                continue
            # compute RMSE between arr0 and arr1 (predict next equals current, error = arr1 - arr0)
            diff = arr1 - arr0
            rmse = np.sqrt(np.mean(diff**2))
            # compute std of target (arr1)
            std = np.std(arr1)
            if std == 0:
                vr = 0.0
            else:
                vr = rmse / std
            vrmse_vals.append(vr)
    naive_vrmse = float(np.mean(vrmse_vals)) if vrmse_vals else None
    return {
        'dataset': dataset_name,
        'file_count': len(file_paths),
        'total_size_bytes': total_size,
        'resolution': (dim_x, dim_y, dim_z) if dim_z is not None else (dim_x, dim_y),
        'n_steps': n_steps,
        'n_trajectories': n_traj,
        'naive_vrmse': naive_vrmse,
    }

if __name__ == '__main__':
    datasets = ['turbulent_radiative_layer_2D', 'helmholtz_staircase', 'viscoelastic_instability', 'active_matter', 'MHD_64']
    results = {d: aggregate_dataset(d) for d in datasets}
    print(json.dumps(results, indent=2))
