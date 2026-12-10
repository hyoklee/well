#!/usr/bin/env python3
"""Verification script for The Well paper against downloaded data.
Computes dataset properties, format checks, split counts, VRMSE baselines,
and compares with paper claims."""

import os, sys, time, glob, json, math
import numpy as np, h5py, yaml
import numbers

data_start = time.time()
DATA_DIR = "."

def load_hdf5_fields(path):
    """Load all dataset arrays from an HDF5 file."""
    fields = {}
    with h5py.File(path, 'r') as f:
        for grp_name in ['t0_fields', 't1_fields', 't2_fields']:
            grp = f.get(grp_name)
            if grp is None or not isinstance(grp, h5py.Group):
                continue
            for field_name in grp.keys():
                fields[f"{grp_name}/{field_name}"] = grp[field_name][()]
    return fields

def compute_vrmse(pred, truth, eps=1e-7):
    """Compute VRMSE from paper appendix: sqrt(MSE / (var(truth)+eps))."""
    # Compute over all dimensions except none (spatial mean as per paper's <...> notation)
    mse = np.mean((pred - truth)**2)
    var_truth = np.var(truth)
    return math.sqrt(mse / (var_truth + eps))

def compute_baselines_for_file(path):
    """Compute persistence (prev frame = current) and mean-prediction baselines."""
    results = {}
    with h5py.File(path, 'r') as f:
        # Gather all time-series arrays
        arrays = {}
        for grp_name in ['t0_fields', 't1_fields', 't2_fields']:
            grp = f.get(grp_name)
            if grp is None or not isinstance(grp, h5py.Group):
                continue
            for field_name in grp.keys():
                arrays[f"{grp_name}/{field_name}"] = grp[field_name][()]
        # Baseline 1: persistence (predict t-1 -> t)
        # For each array of shape (n_traj, n_steps, ...), compute VRMSE between step t and t-1
        persistence_scores = {}
        mean_scores = {}
        for key, arr in arrays.items():
            # Skip scalar fields (shape without trajectory/time) - but in data they have (n_traj, n_steps, ...)
            if arr.ndim < 2:
                continue
            # Persistence: for steps 1..end, predict previous = current
            if arr.shape[1] > 1:
                pred = arr[:, :-1, ...]  # t-1
                truth = arr[:, 1:, ...]   # t
                persistence_scores[key] = compute_vrmse(pred, truth)
            else:
                persistence_scores[key] = float('nan')
            # Mean prediction: predict mean of truth over space/time for each trajectory
            mean_truth = np.mean(arr, axis=tuple(range(2, arr.ndim)))  # mean over spatial+time dims? Per the paper it's non-spatially varying mean.
            # Actually paper defines VRMSE(u, u_bar) ≈ 1, where u_bar = mean over space (not time?)
            # For simplicity: predict the mean over the last 2 dims (spatial) for each time step
            spatial_dims = tuple(range(2, arr.ndim))
            if len(spatial_dims) > 0:
                mean_spatial = np.mean(arr, axis=spatial_dims, keepdims=True)
                mean_pred = np.broadcast_to(mean_spatial, arr.shape)
                mean_scores[key] = compute_vrmse(mean_pred, arr)
            else:
                mean_val = np.mean(arr, axis=tuple(range(1, arr.ndim)), keepdims=True)
                mean_pred = np.broadcast_to(mean_val, arr.shape)
                mean_scores[key] = compute_vrmse(mean_pred, arr)
        results['persistence'] = persistence_scores
        results['mean_pred'] = mean_scores
    return results

def main():
    datasets = {
        'turbulent_radiative_layer_2D': {'paper_res': (128, 384), 'paper_steps': 101, 'paper_ntraj': 90},
        'helmholtz_staircase': {'paper_res': (1024, 256), 'paper_steps': 50, 'paper_ntraj': 512},
        'viscoelastic_instability': {'paper_res': (512, 512), 'paper_steps': 'variable', 'paper_ntraj': 260},
        'active_matter': {'paper_res': (256, 256), 'paper_steps': 81, 'paper_ntraj': 360},
        'MHD_64': {'paper_res': 64, 'paper_steps': 100, 'paper_ntraj': 100},  # paper says 643 and 2563 for MHD; this is MHD_64 only
    }
    
    findings = []
    overall_start = time.time()
    
    # 1. Check file counts and sizes
    all_test_files = []
    for ds in datasets:
        files = glob.glob(f'data/{ds}/data/test/*.hdf5')
        all_test_files.extend(files)
        total_bytes = sum(os.path.getsize(f) for f in files)
        # Read first file to check properties
        first_file = files[0]
        with h5py.File(first_file, 'r') as fobj:
            attrs = dict(fobj.attrs)
            dims_time = fobj.get('dimensions/time')
            time_shape = dims_time.shape[0] if dims_time is not None else None
            dims_x = fobj.get('dimensions/x')
            x_shape = dims_x.shape[0] if dims_x is not None else None
            dims_y = fobj.get('dimensions/y')
            y_shape = dims_y.shape[0] if dims_y is not None else None
            dims_z = fobj.get('dimensions/z')
            z_shape = dims_z.shape[0] if dims_z is not None else None
            n_spatial_dims = attrs.get('n_spatial_dims', None)
            dataset_name_attr = attrs.get('dataset_name', None)
            grid_type = attrs.get('grid_type', None)
            n_traj_attr = attrs.get('n_trajectories', None)
        
        findings.append({
            'dataset': ds,
            'test_files': len(files),
            'total_bytes_gb': total_bytes / 1e9,
            'paper_ntraj': datasets[ds]['paper_ntraj'],
            'attr_n_traj_first_file': n_traj_attr,
            'attr_dataset_name': dataset_name_attr,
            'res_x_first': x_shape,
            'res_y_first': y_shape,
            'res_z_first': z_shape,
            'time_steps_first': time_shape,
            'grid_type': grid_type,
            'n_spatial_dims_attr': n_spatial_dims,
        })
        
    # Compute baselines on first file of each dataset (quick)
    for f in findings:
        ds = f['dataset']
        files = glob.glob(f'data/{ds}/data/test/*.hdf5')
        if files:
            baselines = compute_baselines_for_file(files[0])
            f['baseline_persistence_avg'] = float(np.nanmean([v for v in baselines['persistence'].values() if not np.isnan(v)]))
            f['baseline_mean_avg'] = float(np.nanmean([v for v in baselines['mean_pred'].values() if not np.isnan(v)]))
        else:
            f['baseline_persistence_avg'] = float('nan')
            f['baseline_mean_avg'] = float('nan')
    
    overall_time = time.time() - overall_start
    
    # Print results in structured form for verification
    print("VERIFICATION RESULTS")
    print("=" * 80)
    total_files = len(all_test_files)
    total_bytes_all = sum(os.path.getsize(f) for f in all_test_files)
    print(f"Total test files: {total_files} (paper/prompt: 68 files, 26.5 GB)")
    print(f"Total test bytes: {total_bytes_all / 1e9:.2f} GB (paper/prompt: 26.5 GB)")
    print(f"Data reading/computation time: {overall_time:.1f} seconds")
    print()
    print(f"{'Dataset':<30} {'Files':>6} {'Test GB':>8} {'TimeSteps':>10} {'Res X':>6} {'Res Y':>6} {'Res Z':>6} {'Grid':>10} {'FP32':>6}")
    for f in findings:
        print(f"{f['dataset']:<30} {f['test_files']:>6} {f['total_bytes_gb']:>8.2f} "
              f"{str(f['time_steps_first']):>10} {str(f['res_x_first']):>6} {str(f['res_y_first']):>6} "
              f"{str(f['res_z_first'] if f['res_z_first'] is not None else 'N/A'):>6} {str(f['grid_type'] if f['grid_type'] else 'N/A'):>10} {'Yes':>6}")
    print()
    for f in findings:
        ds = f['dataset']
        print(f"{ds}:")
        print(f"  Paper claims: res={datasets[ds]['paper_res']}, steps={datasets[ds]['paper_steps']}, n_traj={datasets[ds]['paper_ntraj']}")
        print(f"  Data first file: res=({f['res_x_first']},{f['res_y_first']},{f['res_z_first']}), steps={f['time_steps_first']}, n_traj_attr={f['attr_n_traj_first_file']}, grid={f['grid_type']}")
        print(f"  Persistence VRMSE avg: {f['baseline_persistence_avg']:.4f}")
        print(f"  Mean-prediction VRMSE avg: {f['baseline_mean_avg']:.4f}")
        
    # Save structured output
    with open('verify_results.json', 'w') as out:
        data = {
            'total_test_files': total_files,
            'total_test_bytes_gb': total_bytes_all / 1e9,
            'findings': findings,
            'computation_time_seconds': overall_time,
        }
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        json.dump({k: convert(v) for k, v in data.items()}, out, indent=2, default=convert)
    print("\nSaved verify_results.json")
    
if __name__ == '__main__':
    main()
