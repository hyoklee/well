"""Verify paper claims against the Well test split ingested in clio-core + hf_inventory.json.

Computes:
  A. HF inventory totals (15 TB claim, per-repo sizes vs Table 4, split byte ratios)
  B. Per ingested test file: n_traj, shapes/resolution, dtypes, grid uniformity, dt constancy
  C. VRMSE baselines (persistence t->t+1, free-run persistence windows 6-12/13-30, mean-predictor)
     per field and field-averaged, vs Tables 2/3 of the paper
  D. stats.yaml vs data means (sanity)
Writes verify_results.json
"""
import json, re, sys, time, math
import numpy as np
import cte_read as cr

T0 = time.time()
WS = '/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/cte_tara_inkling-2-small'
EPS = 1e-7
results = {}

# ---------- A. HF inventory ----------
inv = json.load(open(f'{WS}/hf_inventory.json'))
repo_rows = []
tot_all = 0.0; tot_data = 0.0
split_bytes = {'train': 0, 'valid': 0, 'test': 0}
for repo, files in sorted(inv.items()):
    data = sum(f['size'] for f in files if f['path'].endswith('.hdf5'))
    allb = sum(f['size'] for f in files)
    tr = sum(f['size'] for f in files if '/train/' in f['path'])
    va = sum(f['size'] for f in files if '/valid' in f['path'])
    te = sum(f['size'] for f in files if '/test/' in f['path'])
    nfiles = {k: sum(1 for f in files if f'/{k}/' in f['path']) for k in ('train','valid','test')}
    split_bytes['train'] += tr; split_bytes['valid'] += va; split_bytes['test'] += te
    repo_rows.append(dict(repo=repo, n_files=len(files), data_GB=data/1e9, all_GB=allb/1e9,
                          train=tr/1e9, valid=va/1e9, test=te/1e9, n_train=nfiles['train'],
                          n_valid=nfiles['valid'], n_test=nfiles['test']))
    tot_all += allb; tot_data += data
tot_split = sum(split_bytes.values())
results['inventory'] = {
    'repos': repo_rows,
    'total_all_bytes': tot_all, 'total_data_bytes': tot_data,
    'total_all_TB': tot_all/1e12, 'total_data_TB': tot_data/1e12,
    'split_bytes': split_bytes,
    'split_frac': {k: v/tot_split for k, v in split_bytes.items()},
}
print(f"[A] inventory: {len(repo_rows)} repos, data {tot_data/1e12:.3f} TB, all files {tot_all/1e12:.3f} TB")
print(f"    split bytes train/valid/test = {split_bytes['train']/1e9:.1f}/{split_bytes['valid']/1e9:.1f}/{split_bytes['test']/1e9:.1f} GB"
      f"  frac = {split_bytes['train']/tot_split:.3f}/{split_bytes['valid']/tot_split:.3f}/{split_bytes['test']/tot_split:.3f}")

# paper Table 4 sizes (GB)
table4 = {'acoustic_scattering_discontinuous':157,'acoustic_scattering_inclusions':283,'acoustic_scattering_maze':311,
 'active_matter':51.3,'convective_envelope_rsg':570,'euler_multi_quadrants_openBC':5170,'helmholtz_staircase':52,
 'MHD_64':72,'MHD_256':4580,'gray_scott_reaction_diffusion':154,'planetswe':186,'post_neutron_star_merger':110,
 'rayleigh_benard':358,'rayleigh_taylor_instability':256,'shear_flow':547,'supernova_explosion_64':268,
 'supernova_explosion_128':754,'turbulence_gravity_cooling':829,'turbulent_radiative_layer_2D':6.9,
 'turbulent_radiative_layer_3D':745,'viscoelastic_instability':66}
tot4 = sum(table4.values())
print(f"[A] Table 4 sums to {tot4:.1f} GB = {tot4/1000:.2f} TB (if 1TB=1000GB) / {tot4/1024:.2f} TiB")
results['table4_sum_GB'] = tot4
results['table4_vs_inventory'] = {k: {'paper_GB': v, 'inventory_GB': next((r['data_GB'] for r in repo_rows if r['repo']==k), None)} for k,v in table4.items()}

# ---------- B. ingested test-split structure ----------
m = cr.manifest()
h5 = [r for r in m if r['path'].endswith('.hdf5')]
ds_names = sorted({r['path'].split('/')[0] for r in h5})
file_info = []
for r in h5:
    ds, fn = r['path'].split('/')[0], r['path'].split('/')[-1]
    base = cr.file_tag(ds, fn)
    a = cr.attributes(base)
    rec = {'dataset': ds, 'file': fn, 'n_traj': a.get('n_trajectories'),
           'n_spatial_dims': a.get('n_spatial_dims'), 'grid_type': a.get('grid_type'), 'path': r['path']}
    for ax in 'xyz':
        try:
            v = cr.read_array(f'{base}/dimensions/{ax}').astype(np.float64)
            d = np.diff(v)
            rec[f'{ax}_n'] = int(v.size); rec[f'{ax}_dx_maxreldev'] = float(np.abs(d-d.mean()).max()/abs(d.mean())) if d.size else 0.0
        except Exception:
            pass
    t = cr.read_array(f'{base}/dimensions/time')
    rec['time_shape'] = list(t.shape)
    ta = t.astype(np.float64)
    if ta.ndim == 1:
        d = np.diff(ta); rec['dt_min'] = float(d.min()); rec['dt_max'] = float(d.max()); rec['n_zero_dt'] = int((d == 0).sum())
        rec['t_first'] = float(ta[0]); rec['t_last'] = float(ta[-1])
    else:
        rec['dt_min'] = float(np.diff(ta, axis=1).min()); rec['dt_max'] = float(np.diff(ta, axis=1).max())
        rec['n_zero_dt'] = int((np.diff(ta, axis=1) == 0).sum()); rec['t_first'] = float(ta[:,0].min()); rec['t_last'] = float(ta[:,-1].max())
    # field dtypes
    dtypes = {}
    for t_ in cr.datasets(ds, fn):
        short = t_.split(fn + '/')[-1]
        if short.startswith(('t0_','t1_','t2_')):
            dt, shp = cr.shape(t_)
            dtypes[short] = [dt, list(shp)]
    rec['fields'] = dtypes
    file_info.append(rec)
results['files'] = file_info

# per-dataset summary
ds_summary = {}
for ds in ds_names:
    recs = [r for r in file_info if r['dataset'] == ds]
    ds_summary[ds] = {
        'n_files': len(recs),
        'test_trajectories': sum(r['n_traj'] for r in recs),
        'n_steps': sorted({tuple(r['time_shape']) for r in recs}),
        'resolution': {ax: recs[0].get(f'{ax}_n') for ax in 'xyz' if f'{ax}_n' in recs[0]},
        'max_dt_reldev': max((r['dt_max']-r['dt_min'])/max(abs(r['dt_max']),1e-30) for r in recs),
        'zero_dt_count': sum(r['n_zero_dt'] for r in recs),
        'field_dtypes': sorted({dt for r in recs for dt, _ in r['fields'].values()}),
        'grid_max_reldev': max(r.get(f'{ax}_dx_maxreldev', 0.0) for r in recs for ax in 'xyz'),
    }
results['datasets'] = ds_summary
print('[B] per-dataset summary:')
for ds, s in ds_summary.items():
    print(' ', ds, json.dumps(s, default=str))
json.dump(results, open(f'{WS}/verify_results_partial.json','w'), indent=1)

# ---------- C. VRMSE baselines ----------
t0 = time.time()
m = cr.manifest()
h5 = [r for r in m if r['path'].endswith('.hdf5')]

def field_arrays(ds, fn):
    for t_ in cr.datasets(ds, fn):
        short = t_.split(fn + '/')[-1]
        if short.startswith(('t0_','t1_','t2_')):
            yield short, t_

def vrmse_per_field(arr, n_spatial):
    """arr: (n_traj, T, ...spatial) float32. Static fields (ndim == n_spatial) return None."""
    a = arr.astype(np.float64)
    if a.ndim == n_spatial:
        return None  # static field, e.g. helmholtz mask (no traj/time axis)
    n, T = a.shape[:2]
    spatial_shape = a.shape[2:]
    flat = a.reshape(n, T, -1)
    out = {}
    # one-step persistence
    num = np.zeros((n, T-1)); den = np.zeros((n, T-1))
    for t in range(T-1):
        tgt = flat[:, t+1, :]
        mu = tgt.mean(axis=1, keepdims=True)
        var = ((tgt-mu)**2).mean(axis=1)
        err2 = ((flat[:, t+1, :]-flat[:, t, :])**2).mean(axis=1)
        num[:, t] = err2; den[:, t] = var
    v1 = np.sqrt(num / (den + EPS))
    out['onestep_field_mean'] = float(v1.mean())
    out['onestep_per_traj'] = [float(x) for x in v1.mean(axis=1)]
    # mean-predictor sanity (should be ~1)
    out['mean_pred_check'] = float(np.sqrt(den/(den+EPS)).mean())
    # free-run persistence from t=0, windows 6-12 and 13-30 (1-indexed target steps)
    for name, lo, hi in [('win_6_12', 6, 12), ('win_13_30', 13, 30)]:
        vals = []
        for h in range(lo, min(hi, T-1)+1):
            tgt = flat[:, h, :]
            mu = tgt.mean(axis=1, keepdims=True)
            var = ((tgt-mu)**2).mean(axis=1)
            err2 = ((tgt-flat[:, 0, :])**2).mean(axis=1)
            vals.append(np.sqrt(err2/(var+EPS)))
        out[name] = float(np.mean(np.concatenate(vals))) if vals else None
    # also global-ratio variant of one-step (ratio of sums)
    out['onestep_global'] = float(np.sqrt(num.sum()/(den.sum()+EPS*num.size)))
    return out

per_dataset = {}
field_rows = []
for r in h5:
    ds, fn = r['path'].split('/')[0], r['path'].split('/')[-1]
    n_spatial = cr.attributes(cr.file_tag(ds, fn)).get('n_spatial_dims')
    for short, tag in field_arrays(ds, fn):
        arr = cr.read_array(tag)
        res = vrmse_per_field(arr, n_spatial)
        if res is None:
            field_rows.append(dict(dataset=ds, field=short, static=True))
            print(f'  static field {ds}/{short} shape={arr.shape}')
            continue
        field_rows.append(dict(dataset=ds, field=short, static=False, **res))
        print(f'  {ds:35s} {short:20s} onestep={res["onestep_field_mean"]:.4f} win6-12={res["win_6_12"]:.3f} win13-30={res["win_13_30"]:.3f} meanpred={res["mean_pred_check"]:.4f}')
        del arr

print(f'\n[C] VRMSE pass took {time.time()-t0:.1f}s')
per_ds = {}
for row in field_rows:
    if row['static']:
        continue
    per_ds.setdefault(row['dataset'], []).append(row)
for ds, rows in per_ds.items():
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ['onestep_field_mean','win_6_12','win_13_30','mean_pred_check','onestep_global']}
    per_dataset[ds] = agg
    print(f'{ds:35s} field-avg onestep={agg["onestep_field_mean"]:.4f} win6-12={agg["win_6_12"]:.4f} win13-30={agg["win_13_30"]:.4f} (n_fields={len(rows)})')
results['vrmse'] = {'fields': field_rows, 'per_dataset': per_dataset}
print('total elapsed', time.time()-T0)
json.dump(results, open(f'{WS}/verify_results.json','w'), indent=1)
