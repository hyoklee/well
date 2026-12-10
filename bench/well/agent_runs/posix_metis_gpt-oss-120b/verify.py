import os, json, h5py, numpy as np

BASE = '/lus/flare/projects/IOWarp/hyoklee/well/agent_runs/posix_metis_gpt-oss-120b'
with open(os.path.join(BASE, 'hf_inventory.json'), 'r') as f:
    inventory = json.load(f)

datasets = ['turbulent_radiative_layer_2D', 'helmholtz_staircase', 'viscoelastic_instability', 'active_matter', 'MHD_64']

report = {}
report['total_bytes'] = sum(e.get('size',0) for entries in inventory.values() for e in entries)

for ds in datasets:
    ds_report = {}
    entries = inventory.get(ds, [])
    splits = {s:{'count':0,'bytes':0} for s in ('train','valid','test')}
    for e in entries:
        path = e['path']
        size = e.get('size',0)
        for split in splits:
            if f'/{split}/' in path:
                splits[split]['count'] += 1
                splits[split]['bytes'] += size
    ds_report['splits'] = splits
    # collect test files
    test_files = []
    for e in entries:
        if '/test/' in e['path'] and e['path'].endswith('.hdf5'):
            full = os.path.join(BASE, 'data', ds, e['path'])
            if os.path.exists(full):
                test_files.append(full)
    ds_report['num_test_files'] = len(test_files)
    if test_files:
        # infer grid shape and time steps from first file
        with h5py.File(test_files[0], 'r') as f:
            dims = f['dimensions']
            grid = tuple(len(dims[k]) for k in ('x','y','z') if k in dims)
            time_steps = len(dims['time'])
            ds_report['grid_shape'] = grid
            ds_report['time_steps'] = time_steps
        # baseline VRMSE (persistence) per array, then average
        vrmses = []
        for fp in test_files:
            with h5py.File(fp, 'r') as f:
                for grp_name in ('t0_fields','t1_fields'):
                    if grp_name in f:
                        for var in f[grp_name]:
                            arr = f[grp_name][var][()]
                            # remove leading singleton dimension if present
                            if arr.shape and arr.shape[0] == 1:
                                arr = arr.squeeze(0)
                            # arr now shape (T, ...)
                            if arr.shape[0] < 2:
                                continue
                            pred = arr[:-1]
                            true = arr[1:]
                            diff = true - pred
                            vrmse = np.sqrt(np.mean(diff**2))
                            vrmses.append(vrmse)
        if vrmses:
            ds_report['baseline_vrmse_mean'] = float(np.mean(vrmses))
            ds_report['baseline_vrmse_std'] = float(np.std(vrmses))
    report[ds] = ds_report

report_path = os.path.join(BASE, 'verification_report.json')
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print('Verification complete. Summary:')
print(json.dumps(report, indent=2))
