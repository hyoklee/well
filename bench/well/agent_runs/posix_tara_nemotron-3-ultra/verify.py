#!/usr/bin/env python
"""
Verification script for "The Well" paper claims.
Checks dataset properties against Table 1, split ratios, data format, and computes baseline VRMSE.
"""

import json
import h5py
import numpy as np
import yaml
import time
from pathlib import Path

# Paper's Table 1 claims
PAPER_CLAIMS = {
    'turbulent_radiative_layer_2D': {
        'coord_system': '(x,y)',
        'resolution': '128×384',
        'n_steps': 101,
        'n_traj': 90,
    },
    'helmholtz_staircase': {
        'coord_system': '(x,y)',
        'resolution': '1024×256',
        'n_steps': 50,
        'n_traj': 512,
    },
    'viscoelastic_instability': {
        'coord_system': '(x,y)',
        'resolution': '512×512',
        'n_steps': 'variable',
        'n_traj': 260,
    },
    'active_matter': {
        'coord_system': '(x,y)',
        'resolution': '256×256',
        'n_steps': 81,
        'n_traj': 360,
    },
    'MHD_64': {
        'coord_system': '(x,y,z)',
        'resolution': '64^3',
        'n_steps': 100,
        'n_traj': 100,
    },
}

# Known test file trajectories per file (from direct inspection)
TEST_TRAJS_PER_FILE = {
    'turbulent_radiative_layer_2D': 1,
    'helmholtz_staircase': 3,
    'viscoelastic_instability': 2,
    'active_matter': 2,
    'MHD_64': 1,
}

DATA_ROOT = Path('/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_nemotron-3-ultra/data')
INVENTORY_PATH = Path('/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_nemotron-3-ultra/hf_inventory.json')


def load_inventory():
    with open(INVENTORY_PATH, 'r') as f:
        return json.load(f)


def get_hdf5_files(inventory, dataset_name, split):
    """Get list of HDF5 files for a dataset and split."""
    files = inventory.get(dataset_name, [])
    return [f for f in files if f['path'].startswith(f'data/{split}/') and f['path'].endswith('.hdf5')]


def estimate_trajectories(inventory, dataset_name):
    """Estimate total trajectories from file sizes."""
    test_files = get_hdf5_files(inventory, dataset_name, 'test')
    if not test_files:
        return None
    
    test_traj_per_file = TEST_TRAJS_PER_FILE.get(dataset_name, 1)
    test_size = test_files[0]['size']
    size_per_traj = test_size / test_traj_per_file
    
    total = 0
    for split in ['train', 'valid', 'test']:
        files = get_hdf5_files(inventory, dataset_name, split)
        for f in files:
            total += round(f['size'] / size_per_traj)
    return total


def check_dataset_structure(dataset_name):
    """Check a single test file for structure, resolution, n_steps, data type, time uniformity."""
    test_dir = DATA_ROOT / dataset_name / 'data' / 'test'
    hdf5_files = list(test_dir.glob('*.hdf5'))
    if not hdf5_files:
        return None
    
    # Check first file
    fpath = hdf5_files[0]
    with h5py.File(fpath, 'r') as f:
        result = {
            'file': fpath.name,
            'attrs': dict(f.attrs),
            'n_trajectories': f.attrs.get('n_trajectories', 'N/A'),
            'grid_type': f.attrs.get('grid_type', 'N/A'),
            'n_spatial_dims': f.attrs.get('n_spatial_dims', 'N/A'),
        }
        
        # Dimensions
        dims = f['dimensions']
        result['time_shape'] = dims['time'].shape
        result['time_dtype'] = str(dims['time'].dtype)
        result['time_values'] = dims['time'][:]
        
        # Check time step uniformity
        time_vals = result['time_values']
        if len(time_vals) > 1:
            dt = np.diff(time_vals)
            result['dt_mean'] = float(np.mean(dt))
            result['dt_std'] = float(np.std(dt))
            result['dt_min'] = float(np.min(dt))
            result['dt_max'] = float(np.max(dt))
            result['time_uniform'] = bool(np.allclose(dt, dt[0], rtol=1e-5))
        else:
            result['time_uniform'] = True
            result['dt_mean'] = result['dt_std'] = result['dt_min'] = result['dt_max'] = 0.0
        
        # Spatial dimensions
        spatial_dims = {}
        for key in dims.keys():
            if key != 'time':
                spatial_dims[key] = dims[key].shape[0]
        result['spatial_dims'] = spatial_dims
        
        # Check fields data type and shape
        fields_info = {}
        for group_name in ['t0_fields', 't1_fields', 't2_fields']:
            if group_name in f:
                group = f[group_name]
                for field_name in group.keys():
                    ds = group[field_name]
                    fields_info[field_name] = {
                        'shape': ds.shape,
                        'dtype': str(ds.dtype),
                        'sample_varying': ds.attrs.get('sample_varying', 'N/A'),
                        'time_varying': ds.attrs.get('time_varying', 'N/A'),
                    }
        result['fields'] = fields_info
        
        # Resolution from first field
        first_field = list(fields_info.values())[0]
        shape = first_field['shape']
        if len(shape) >= 4:  # (n_traj, n_steps, ...spatial...)
            result['n_steps_from_data'] = shape[1]
            result['spatial_shape_from_data'] = shape[2:-1] if shape[-1] in [2, 3] else shape[2:]
        
        return result


def compute_identity_vrmse(dataset_name):
    """Compute VRMSE for identity baseline (next frame = current frame)."""
    test_dir = DATA_ROOT / dataset_name / 'data' / 'test'
    hdf5_files = list(test_dir.glob('*.hdf5'))
    if not hdf5_files:
        return None
    
    all_vrmse = []
    
    for fpath in hdf5_files[:3]:  # Sample first 3 files for speed
        with h5py.File(fpath, 'r') as f:
            # Get all time-varying fields
            for group_name in ['t0_fields', 't1_fields', 't2_fields']:
                if group_name not in f:
                    continue
                group = f[group_name]
                for field_name in group.keys():
                    ds = group[field_name]
                    if not ds.attrs.get('time_varying', False):
                        continue
                    
                    data = ds[:]  # Shape: (n_traj, n_steps, ...spatial..., [components])
                    n_traj, n_steps = data.shape[0], data.shape[1]
                    
                    if n_steps < 2:
                        continue
                    
                    # Identity prediction: predict t+1 using t
                    # For each trajectory and each time step t=0 to n_steps-2
                    for traj_idx in range(n_traj):
                        for t in range(n_steps - 1):
                            current = data[traj_idx, t]
                            target = data[traj_idx, t + 1]
                            
                            # Compute VRMSE
                            # VRMSE = sqrt(mean((pred - target)^2) / (var(target) + eps))
                            mse = np.mean((current - target) ** 2)
                            target_var = np.var(target) + 1e-7
                            vrmse = np.sqrt(mse / target_var)
                            all_vrmse.append(float(vrmse))
    
    if all_vrmse:
        return {
            'mean': float(np.mean(all_vrmse)),
            'std': float(np.std(all_vrmse)),
            'median': float(np.median(all_vrmse)),
            'min': float(np.min(all_vrmse)),
            'max': float(np.max(all_vrmse)),
            'n_samples': len(all_vrmse),
        }
    return None


def check_split_ratios(inventory, dataset_name):
    """Check if the 0.8/0.1/0.1 split holds."""
    train_files = get_hdf5_files(inventory, dataset_name, 'train')
    valid_files = get_hdf5_files(inventory, dataset_name, 'valid')
    test_files = get_hdf5_files(inventory, dataset_name, 'test')
    
    test_traj_per_file = TEST_TRAJS_PER_FILE.get(dataset_name, 1)
    test_size = test_files[0]['size'] if test_files else 0
    size_per_traj = test_size / test_traj_per_file if test_traj_per_file > 0 else 1
    
    train_trajs = sum(round(f['size'] / size_per_traj) for f in train_files)
    valid_trajs = sum(round(f['size'] / size_per_traj) for f in valid_files)
    test_trajs = sum(round(f['size'] / size_per_traj) for f in test_files)
    total = train_trajs + valid_trajs + test_trajs
    
    if total == 0:
        return None
    
    return {
        'train_trajs': train_trajs,
        'valid_trajs': valid_trajs,
        'test_trajs': test_trajs,
        'total_trajs': total,
        'train_ratio': train_trajs / total,
        'valid_ratio': valid_trajs / total,
        'test_ratio': test_trajs / total,
        'expected_train': 0.8,
        'expected_valid': 0.1,
        'expected_test': 0.1,
    }


def format_resolution(spatial_dims, n_spatial_dims):
    """Format resolution as string."""
    if n_spatial_dims == 2:
        dims = list(spatial_dims.values())
        return f"{dims[0]}×{dims[1]}"
    elif n_spatial_dims == 3:
        dims = list(spatial_dims.values())
        if dims[0] == dims[1] == dims[2]:
            return f"{dims[0]}^3"
        return f"{dims[0]}×{dims[1]}×{dims[2]}"
    return "unknown"


def main():
    start_time = time.time()
    
    inventory = load_inventory()
    
    print("=" * 80)
    print("VERIFICATION OF 'THE WELL' PAPER CLAIMS")
    print("=" * 80)
    print()
    
    results = {}
    
    for dataset_name in ['turbulent_radiative_layer_2D', 'helmholtz_staircase', 
                          'viscoelastic_instability', 'active_matter', 'MHD_64']:
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*80}")
        
        paper = PAPER_CLAIMS[dataset_name]
        print(f"\n--- Paper Claims (Table 1) ---")
        for k, v in paper.items():
            print(f"  {k}: {v}")
        
        # Check structure from test file
        print(f"\n--- Data Structure (from test file) ---")
        struct = check_dataset_structure(dataset_name)
        if struct:
            print(f"  File: {struct['file']}")
            print(f"  n_trajectories (per file): {struct['n_trajectories']}")
            print(f"  grid_type: {struct['grid_type']}")
            print(f"  n_spatial_dims: {struct['n_spatial_dims']}")
            print(f"  spatial_dims: {struct['spatial_dims']}")
            resolution = format_resolution(struct['spatial_dims'], struct['n_spatial_dims'])
            print(f"  Resolution: {resolution}")
            print(f"  Time shape: {struct['time_shape']}")
            print(f"  Time dtype: {struct['time_dtype']}")
            print(f"  Time uniform: {struct['time_uniform']}")
            print(f"  dt (mean±std): {struct['dt_mean']:.6f}±{struct['dt_std']:.6f}")
            print(f"  dt range: [{struct['dt_min']:.6f}, {struct['dt_max']:.6f}]")
            print(f"  n_steps from data: {struct.get('n_steps_from_data', 'N/A')}")
            print(f"  Spatial shape from data: {struct.get('spatial_shape_from_data', 'N/A')}")
            print(f"  Fields:")
            for fname, finfo in struct['fields'].items():
                print(f"    {fname}: shape={finfo['shape']}, dtype={finfo['dtype']}, "
                      f"sample_varying={finfo['sample_varying']}, time_varying={finfo['time_varying']}")
        
        # Compare with paper
        print(f"\n--- Comparison with Paper (Table 1) ---")
        if struct:
            # Resolution
            paper_res = paper['resolution']
            data_res = resolution
            res_match = paper_res.replace('×', 'x').replace('^3', '³') == data_res.replace('×', 'x').replace('^3', '³')
            print(f"  Resolution: Paper={paper_res}, Data={data_res} -> {'MATCH' if res_match else 'MISMATCH'}")
            
            # n_steps
            paper_nsteps = paper['n_steps']
            data_nsteps = struct.get('n_steps_from_data', 'N/A')
            if isinstance(paper_nsteps, int):
                nsteps_match = paper_nsteps == data_nsteps
                print(f"  n_steps: Paper={paper_nsteps}, Data={data_nsteps} -> {'MATCH' if nsteps_match else 'MISMATCH'}")
            else:
                print(f"  n_steps: Paper={paper_nsteps} (variable), Data={data_nsteps} -> {'CHECK' if data_nsteps != 'N/A' else 'N/A'}")
            
            # Data type
            all_fp32 = all(finfo['dtype'] == 'float32' for finfo in struct['fields'].values())
            print(f"  fp32 storage: {'YES' if all_fp32 else 'NO'} (all fields float32)")
            
            # Uniform grid
            uniform_grid = struct['grid_type'] == 'cartesian'
            print(f"  Uniform grid: {'YES' if uniform_grid else 'NO'} (grid_type={struct['grid_type']})")
            
            # Constant time steps
            print(f"  Constant time steps: {'YES' if struct['time_uniform'] else 'NO'}")
        
        # Estimated trajectories from inventory
        print(f"\n--- Trajectory Counts (from inventory file sizes) ---")
        est_trajs = estimate_trajectories(inventory, dataset_name)
        paper_ntraj = paper['n_traj']
        if est_trajs:
            print(f"  Paper n_traj: {paper_ntraj}")
            print(f"  Estimated from inventory: {est_trajs}")
            print(f"  Match: {'YES' if est_trajs == paper_ntraj else 'NO'}")
            if est_trajs != paper_ntraj:
                print(f"  Difference: {abs(est_trajs - paper_ntraj)} ({abs(est_trajs - paper_ntraj)/paper_ntraj*100:.1f}%)")
        
        # Split ratios
        print(f"\n--- Train/Valid/Test Split ---")
        split_info = check_split_ratios(inventory, dataset_name)
        if split_info:
            print(f"  Estimated trajectories: train={split_info['train_trajs']}, "
                  f"valid={split_info['valid_trajs']}, test={split_info['test_trajs']}, "
                  f"total={split_info['total_trajs']}")
            print(f"  Ratios: train={split_info['train_ratio']:.3f}, "
                  f"valid={split_info['valid_ratio']:.3f}, test={split_info['test_ratio']:.3f}")
            print(f"  Expected: train=0.800, valid=0.100, test=0.100")
            train_ok = abs(split_info['train_ratio'] - 0.8) < 0.05
            valid_ok = abs(split_info['valid_ratio'] - 0.1) < 0.05
            test_ok = abs(split_info['test_ratio'] - 0.1) < 0.05
            print(f"  Split matches 0.8/0.1/0.1: train={'YES' if train_ok else 'NO'}, "
                  f"valid={'YES' if valid_ok else 'NO'}, test={'YES' if test_ok else 'NO'}")
        
        # Identity baseline VRMSE
        print(f"\n--- Identity Baseline VRMSE (next frame = current frame) ---")
        vrmse = compute_identity_vrmse(dataset_name)
        if vrmse:
            print(f"  Mean VRMSE: {vrmse['mean']:.4f}")
            print(f"  Std VRMSE:  {vrmse['std']:.4f}")
            print(f"  Median:     {vrmse['median']:.4f}")
            print(f"  Range:      [{vrmse['min']:.4f}, {vrmse['max']:.4f}]")
            print(f"  N samples:  {vrmse['n_samples']}")
            print(f"  (VRMSE > 1 means worse than predicting spatial mean)")
            
            # Compare with paper's Table 2
            # Table 2 values for these datasets:
            table2_vrmse = {
                'turbulent_radiative_layer_2D': 0.5001,  # FNO
                'helmholtz_staircase': 0.00046,
                'viscoelastic_instability': 0.7116,
                'active_matter': 0.2623,
                'MHD_64': 0.3605,
            }
            if dataset_name in table2_vrmse:
                best_model_vrmse = table2_vrmse[dataset_name]
                print(f"  Paper best model (Table 2): {best_model_vrmse:.4f}")
                print(f"  Identity baseline: {vrmse['mean']:.4f}")
                print(f"  Ratio (identity/best): {vrmse['mean']/best_model_vrmse:.2f}x")
        
        results[dataset_name] = {
            'paper': paper,
            'structure': struct,
            'est_trajs': est_trajs,
            'split': split_info,
            'vrmse': vrmse,
        }
    
    # Total dataset size
    print(f"\n{'='*80}")
    print("TOTAL DATASET SIZE (from inventory)")
    print(f"{'='*80}")
    total_gb = 0
    for dataset_name in ['turbulent_radiative_layer_2D', 'helmholtz_staircase', 
                          'viscoelastic_instability', 'active_matter', 'MHD_64']:
        files = inventory.get(dataset_name, [])
        hdf5_files = [f for f in files if f['path'].endswith('.hdf5')]
        size_gb = sum(f['size'] for f in hdf5_files) / (1024**3)
        total_gb += size_gb
        print(f"  {dataset_name}: {size_gb:.2f} GB ({len(hdf5_files)} files)")
    
    print(f"\n  Total for 5 datasets: {total_gb:.2f} GB")
    print(f"  Paper claims 15 TB total for 16 datasets")
    print(f"  These 5 are {total_gb/1024:.2f} TB of 15 TB = {total_gb/1024/15*100:.1f}%")
    
    # Time elapsed
    elapsed = time.time() - start_time
    print(f"\n{'='*80}")
    print(f"Verification completed in {elapsed:.1f} seconds")
    print(f"{'='*80}")
    
    return results


if __name__ == '__main__':
    main()