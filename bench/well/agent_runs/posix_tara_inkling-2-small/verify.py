#!/usr/bin/env python
"""Verify 'The Well' paper claims against the local test-split data.

Usage: /lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py
Writes verify_results.json in the same directory and prints a summary.
"""
import glob, json, os, sys, time
import numpy as np
import h5py

BASE = '/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_tara_inkling-2-small'
DATA = os.path.join(BASE, 'data')
DATASETS = ['turbulent_radiative_layer_2D', 'helmholtz_staircase',
            'viscoelastic_instability', 'active_matter', 'MHD_64']
T0 = time.time()

results = {'datasets': {}, 'inventory': {}, 'timing': {}}

# ---------- 1. HF inventory vs paper (15 TB, Table 4) ----------
inv = json.load(open(os.path.join(BASE, 'hf_inventory.json')))
tot_bytes = sum(f['size'] for files in inv.values() for f in files)
per_repo = {k: sum(f['size'] for f in v) for k, v in inv.items()}
n_files = sum(len(v) for v in inv.values())
results['inventory'] = {
    'n_repos': len(inv), 'n_files': n_files,
    'total_bytes': tot_bytes,
    'total_TB_1e12': tot_bytes / 1e12,
    'total_TiB': tot_bytes / 2**40,
    'per_repo_GB': {k: v / 1e9 for k, v in sorted(per_repo.items())},
}
TABLE4_GB = {'acoustic_scattering_discontinuous':157,'acoustic_scattering_inclusions':283,
             'acoustic_scattering_maze':311,'active_matter':51.3,'convective_envelope_rsg':570,
             'euler_multi_quadrants':5170,'helmholtz_staircase':52,'MHD_256':4580,'MHD_64':72,
             'gray_scott_reaction_diffusion':154,'planetswe':186,'post_neutron_star_merger':110,
             'rayleigh_benard':358,'rayleigh_taylor_instability':256,'shear_flow':547,
             'supernova_explosion_128':754,'supernova_explosion_64':268,
             'turbulence_gravity_cooling':829,'turbulent_radiative_layer_2D':6.9,
             'turbulent_radiative_layer_3D':745,'viscoelastic_instability':66}
print('=== HF inventory ===')
print(f"repos={len(inv)} files={n_files} total={tot_bytes/1e12:.3f} TB (1e12) = {tot_bytes/2**40:.2f} TiB")
print(f"sum of paper Table 4 = {sum(TABLE4_GB.values()):.1f} GB = {sum(TABLE4_GB.values())/1000:.2f} TB")
INV_ALIAS = {'euler_multi_quadrants': 'euler_multi_quadrants_openBC'}
for k, v in sorted(TABLE4_GB.items()):
    inv_key = INV_ALIAS.get(k, k)
    if inv_key in per_repo:
        per_repo[k] = per_repo[inv_key]
    if k in per_repo:
        print(f'  {k:40s} paper={v:8.1f}GB  inventory={per_repo[k]/1e9:8.2f}GB  ratio={per_repo[k]/1e9/v:.3f}')
    else:
        print(f'  {k:40s} paper={v:8.1f}GB  MISSING from inventory')

# ---------- 2. Per-dataset scan: structure, dtypes, stats, baselines ----------
PAPER_TABLE1 = {  # dataset: (resolution_str, n_steps, n_traj, cs)
    'turbulent_radiative_layer_2D': ('128x384', 101, 90),
    'helmholtz_staircase':          ('1024x256', 50, 512),
    'viscoelastic_instability':     ('512x512', None, 260),   # variable steps
    'active_matter':                ('256x256', 81, 360),
    'MHD_64':                       ('64^3', 100, 100),
}

def field_list(h):
    out = []
    for grp in ('t0_fields', 't1_fields', 't2_fields'):
        if grp in h:
            for k in h[grp]:
                out.append((f'{grp}/{k}', h[grp][k]))
    return out

def spatial_axes(ndim):
    # axes to keep for "spatial" mean: everything except traj(0) and time(1)
    return tuple(range(2, ndim))

for ds in DATASETS:
    files = sorted(glob.glob(os.path.join(DATA, ds, 'data', 'test', '*.hdf5')))
    ds_res = {
        'files': len(files), 'n_traj': 0, 'n_steps_set': set(),
        'dtypes': set(), 'resolutions': set(), 'n_spatial_dims': set(),
        'grid_type': set(), 'dataset_name_attr': set(),
        'time_uniform_max_rel_dev': 0.0, 'grid_max_relstd': 0.0,
        'nan_count': 0, 'inf_count': 0, 'total_bytes': 0,
        'file_bytes': 0,
        'fields': {},   # field -> accumulators
        'steps_per_file': [],
        'time_2d': False,
        'zero_dt_events': 0,
        'n_scalars': None,
    }
    for f in files:
        ds_res['file_bytes'] += os.path.getsize(f)
        with h5py.File(f, 'r') as h:
            ds_res['n_traj'] += int(h.attrs.get('n_trajectories', 0))
            ds_res['n_spatial_dims'].add(int(h.attrs.get('n_spatial_dims', -1)))
            ds_res['grid_type'].add(str(h.attrs.get('grid_type')))
            ds_res['dataset_name_attr'].add(str(h.attrs.get('dataset_name')))
            t = h['dimensions/time']
            tvec = t[:]
            if tvec.ndim == 2:
                ds_res['time_2d'] = True
                for row in tvec:
                    d = np.diff(row)
                    ds_res['zero_dt_events'] += int((d == 0).sum())
                    if np.all(d != 0):
                        ds_res['time_uniform_max_rel_dev'] = max(ds_res['time_uniform_max_rel_dev'],
                            float(np.max(np.abs(d - d.mean()) / d.mean())))
            else:
                d = np.diff(tvec)
                ds_res['time_uniform_max_rel_dev'] = max(ds_res['time_uniform_max_rel_dev'],
                    float(np.max(np.abs(d - d.mean()) / d.mean())))
            for dim in h['dimensions']:
                if dim == 'time':
                    continue
                g = h['dimensions'][dim][:].astype(np.float64)
                d = np.diff(g)
                if len(d):
                    ds_res['grid_max_relstd'] = max(ds_res['grid_max_relstd'], float(d.std() / d.mean()))
            # fields
            for name, hdf5ds in field_list(h):
                arr = hdf5ds[:]
                ds_res['total_bytes'] += arr.nbytes
                ds_res['dtypes'].add(str(arr.dtype))
                if arr.ndim >= 3:
                    nstp = arr.shape[1]
                    ds_res['n_steps_set'].add(int(nstp))
                    ds_res['steps_per_file'].append(int(nstp))
                # resolution (spatial dims only)
                if arr.ndim >= 3:
                    res = arr.shape[2:-1] if name.startswith('t1_fields') or name.startswith('t2_fields') else arr.shape[2:]
                    # vector/tensor trailing dims: need to know how many trailing dims are components
                    # infer from group: t1 -> last dim is vector, t2 -> last two dims are tensor
                    ndim_total = arr.ndim
                    ncomp = {'t0_fields': 0, 't1_fields': 1, 't2_fields': 2}[name.split('/')[0]]
                    res = arr.shape[2:ndim_total - ncomp] if ncomp else arr.shape[2:]
                    ds_res['resolutions'].add(tuple(res))
                # NaN / Inf
                nan_c = int(np.isnan(arr).sum()); inf_c = int(np.isinf(arr).sum())
                ds_res['nan_count'] += nan_c; ds_res['inf_count'] += inf_c
                # accumulate stats and baselines
                acc = ds_res['fields'].setdefault(name, {
                    'count': 0, 'sum': 0.0, 'sumsq': 0.0,
                    'num_1step': 0.0, 'den_1step': 0.0,
                    'num_zero': 0.0, 'den_zero': 0.0,
                    'roll_num': np.zeros(128, dtype=np.float64),
                    'roll_den': np.zeros(128, dtype=np.float64),
                    'sumabs_mean': 0.0,
                })
                a = arr.astype(np.float64)
                if a.ndim >= 3:
                    sp = spatial_axes(a.ndim)
                    ax = tuple(range(2, a.ndim))
                    # per-slice stats
                    flat = a.reshape(a.shape[0], a.shape[1], -1)
                    acc['count'] += flat.size
                    acc['sum'] += float(flat.sum())
                    acc['sumsq'] += float((flat**2).sum())
                    for b in range(a.shape[0]):
                        x = a[b]  # (T, ...)
                        T = x.shape[0]
                        xf = x.reshape(T, -1)
                        # one-step persistence
                        diff = xf[1:] - xf[:-1]
                        truth = xf[1:]
                        tmean = truth.mean(axis=1, keepdims=True)
                        acc['num_1step'] += float((diff**2).sum())
                        acc['den_1step'] += float(((truth - tmean)**2).sum())
                        acc['num_zero'] += float((truth**2).sum())
                        acc['den_zero'] += float(((truth - tmean)**2).sum())
                        # autoregressive persistence rollout from x0
                        x0 = xf[0:1]
                        for k in range(1, T):
                            tk = xf[k:k+1]
                            tm = tk.mean()
                            acc['roll_num'][k-1] += float(((tk - x0)**2).sum())
                            acc['roll_den'][k-1] += float(((tk - tm)**2).sum())
                else:
                    # static field (e.g. mask): stats only
                    acc['count'] += a.size
                    acc['sum'] += float(a.sum())
                    acc['sumsq'] += float((a**2).sum())
    # finalize per-field metrics
    fld_out = {}
    for name, acc in ds_res['fields'].items():
        cnt = acc['count']
        mean = acc['sum'] / cnt if cnt else float('nan')
        var = acc['sumsq'] / cnt - mean**2 if cnt else float('nan')
        vrmse_1s = float(np.sqrt(acc['num_1step'] / acc['den_1step'])) if acc['den_1step'] > 0 else None
        vrmse_zero = float(np.sqrt(acc['num_zero'] / acc['den_zero'])) if acc['den_zero'] > 0 else None
        roll = np.full(128, np.nan)
        mask = acc['roll_den'] > 0
        roll[mask] = np.sqrt(acc['roll_num'][mask] / acc['roll_den'][mask])
        w612 = float(np.nanmean(roll[5:12])) if np.any(~np.isnan(roll[5:12])) else None   # steps 6..12
        w1330 = float(np.nanmean(roll[12:30])) if np.any(~np.isnan(roll[12:30])) else None  # steps 13..30
        fld_out[name] = {
            'mean': mean, 'std': float(np.sqrt(max(var, 0.0))),
            'vrmse_onestep_persistence': vrmse_1s,
            'vrmse_zero_predictor': vrmse_zero,
            'rollout_vrmse_by_step': [None if np.isnan(v) else float(v) for v in roll[: max(np.where(mask)[0]) + 1]] if mask.any() else [],
            'rollout_vrmse_win_6_12': w612,
            'rollout_vrmse_win_13_30': w1330,
        }
    ds_res['fields'] = fld_out
    ds_res['n_steps_set'] = sorted(ds_res['n_steps_set'])
    ds_res['resolutions'] = sorted(ds_res['resolutions'])
    ds_res['dtypes'] = sorted(ds_res['dtypes'])
    ds_res['grid_type'] = sorted(ds_res['grid_type'])
    ds_res['dataset_name_attr'] = sorted(ds_res['dataset_name_attr'])
    ds_res['n_spatial_dims'] = sorted(ds_res['n_spatial_dims'])
    # mean over fields (excluding static mask-like fields with no temporal axis)
    dyn = {k: v for k, v in fld_out.items() if v['vrmse_onestep_persistence'] is not None}
    if dyn:
        ds_res['vrmse_onestep_mean_over_fields'] = float(np.mean([v['vrmse_onestep_persistence'] for v in dyn.values()]))
        ds_res['rollout_win_6_12_mean_over_fields'] = float(np.nanmean([v['rollout_vrmse_win_6_12'] for v in dyn.values()]))
        ds_res['rollout_win_13_30_mean_over_fields'] = float(np.nanmean([v['rollout_vrmse_win_13_30'] for v in dyn.values()]))
    results['datasets'][ds] = ds_res
    el = time.time() - T0
    print(f'--- {ds}: files={len(files)} traj={ds_res["n_traj"]} fields={list(fld_out)} elapsed={el:.1f}s', flush=True)

results['timing']['total_seconds'] = time.time() - T0
with open(os.path.join(BASE, 'verify_results.json'), 'w') as f:
    json.dump(results, f, indent=1, default=str)
print('TOTAL TIME', time.time() - T0)
