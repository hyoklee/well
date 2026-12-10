import json, time
import numpy as np
import sys, os
sys.path.append(os.path.abspath('.'))
# Load environment variables from clio_env.sh
env_path = os.path.join(os.path.abspath('.'), 'clio_env.sh')
if os.path.exists(env_path):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('export '):
                # format: export VAR=val
                parts = line[len('export '):].split('=', 1)
                if len(parts) == 2:
                    var, val = parts
                    os.environ[var] = val
import cte_read as cr

DATASETS = ["turbulent_radiative_layer_2D", "helmholtz_staircase", "viscoelastic_instability", "active_matter", "MHD_64"]

def compute_dataset_stats():
    results = {}
    for ds in DATASETS:
        manifest = cr.manifest([ds])
        # total size bytes of ingested files (including stats.yaml)
        total_bytes = sum(row["size"] for row in manifest)
        # count hdf5 files
        hdf5_files = [row for row in manifest if row["path"].endswith(".hdf5")]
        n_files = len(hdf5_files)
        # collect per-file trajectory counts from root attributes if available
        traj_counts = []
        for row in hdf5_files:
            tag = cr.file_tag(ds, row["path"].split('/')[-1])
            attrs = cr.attributes(tag)
            if attrs.get("n_trajectories") is not None:
                traj_counts.append(int(attrs["n_trajectories"]))
        n_traj_total = sum(traj_counts) if traj_counts else None
        # compute simple baseline VRMSE (predict next frame = current)
        vrmse_list = []
        for row in hdf5_files:
            filename = row["path"].split('/')[-1]
            # get all dataset tags inside the file
            tags = cr.datasets(ds, filename)
            # group by field name
            fields = {}
            for tag in tags:
                # tag looks like well/<ds>/<file>.hdf5/t0_fields/velocity etc.
                parts = tag.split('/')
                if len(parts) < 4:
                    continue
                time_grp = parts[-2]  # e.g., t0_fields or t1_fields
                field = parts[-1]
                fields.setdefault(field, {})[time_grp] = tag
            for field, grp in fields.items():
                if "t0_fields" in grp and "t1_fields" in grp:
                    arr0 = cr.read_array(grp["t0_fields"])
                    arr1 = cr.read_array(grp["t1_fields"])
                    # ensure same shape
                    if arr0.shape != arr1.shape:
                        continue
                    mse = np.mean((arr1 - arr0) ** 2)
                    std = np.std(arr1)
                    if std == 0:
                        continue
                    vrmse = np.sqrt(mse) / std
                    vrmse_list.append(vrmse)
        baseline_vrmse = float(np.mean(vrmse_list)) if vrmse_list else None
        results[ds] = {
            "total_bytes": total_bytes,
            "n_hdf5_files": n_files,
            "n_trajectories": n_traj_total,
            "baseline_vrmse": baseline_vrmse,
        }
    return results

if __name__ == "__main__":
    try:
        start = time.time()
        stats = compute_dataset_stats()
        elapsed = time.time() - start
        out = {"elapsed_seconds": elapsed, "datasets": stats}
        print(json.dumps(out, indent=2))
        # also write to a file for later use
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_results.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    except Exception as e:
        import traceback, sys
        err = traceback.format_exc()
        sys.stderr.write(err)
        # write error file
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_error.txt")
        with open(out_path, "w") as f:
            f.write(err)
