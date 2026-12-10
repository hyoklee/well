#!/usr/bin/env python
"""Verify the claims of "The Well" paper (arXiv:2412.00568, paper.txt) against
the Well data ingested in the running clio-core runtime, plus the local
Hugging Face inventory hf_inventory.json.

Run from this directory:
    source ./clio_env.sh && /lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python verify.py
(If the environment is not sourced, the script re-sources ./clio_env.sh itself.)

Writes verification_results.json next to this script and prints a report.
Reads only from clio-core (cte_read) and local files; downloads nothing.
"""
import os
import sys
import json
import time
import re
import subprocess
import collections

HERE = os.path.dirname(os.path.abspath(__file__))

# --- make sure the clio-core client environment is set (idempotent) ----------
if "CLIO_SERVER_CONF" not in os.environ:
    env = subprocess.run(["bash", "-c", "source ./clio_env.sh && env"],
                         capture_output=True, text=True, cwd=HERE)
    for line in env.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)

sys.path.insert(0, HERE)
import numpy as np
import yaml
import cte_read as cr

EPS = 1e-7  # epsilon of the paper's VMSE/VRMSE definition (Sec. E.3)
RESULTS = {"phases": {}, "inventory": {}, "manifest": {}, "files": {},
           "grids_time": {}, "stats_yaml": {}, "vrmse": {}}
T0 = time.time()


def phase(name, fn):
    t = time.time()
    out = fn()
    RESULTS["phases"][name] = {"seconds": round(time.time() - t, 2)}
    print(f"\n### phase {name}: {time.time()-t:.1f}s")
    return out


# =============================================================================
# Phase A: Hugging Face inventory (local file hf_inventory.json)
# =============================================================================
TABLE4_GB = {  # paper Table 4 "Size (GB)" column
    "acoustic_scattering_discontinuous": 157, "acoustic_scattering_inclusions": 283,
    "acoustic_scattering_maze": 311, "active_matter": 51.3,
    "convective_envelope_rsg": 570, "euler_multi_quadrants": 5170,
    "helmholtz_staircase": 52, "MHD_256": 4580, "MHD_64": 72,
    "gray_scott_reaction_diffusion": 154, "planetswe": 186,
    "post_neutron_star_merger": 110, "rayleigh_benard": 358,
    "rayleigh_taylor_instability": 256, "shear_flow": 547,
    "supernova_explosion_128": 754, "supernova_explosion_64": 268,
    "turbulence_gravity_cooling": 829, "turbulent_radiative_layer_2D": 6.9,
    "turbulent_radiative_layer_3D": 745, "viscoelastic_instability": 66,
}
TABLE1 = {  # paper Table 1: dataset -> (CS, resolution, n_steps, n_traj)
    "active_matter": ("(x,y)", "256x256", 81, 360),
    "helmholtz_staircase": ("(x,y)", "1024x256", 50, 512),
    "MHD": ("(x,y,z)", "64^3 and 256^3", 100, 100),
    "turbulent_radiative_layer_2D": ("(x,y)", "128x384", 101, 90),
    "viscoelastic_instability": ("(x,y)", "512x512", "variable", 260),
}
TABLE2 = {  # one-step VRMSE on test (paper Table 2): FNO, TFNO, U-net, CNextU-net
    "turbulent_radiative_layer_2D": [0.5001, 0.5016, 0.2418, 0.1956],
    "helmholtz_staircase": [0.00046, 0.00346, 0.01931, 0.02758],
    "MHD_64": [0.3605, 0.3561, 0.1798, 0.1633],
    "active_matter": [0.2623, 0.2572, 0.1034, 0.0474],
    "viscoelastic_instability": [0.7116, 0.6999, 4.2986, 0.9368],
}
TABLE3 = {  # rollout windows 6:12, 13:30 (paper Table 3)
    "turbulent_radiative_layer_2D": {"FNO": [1.79, 3.54], "TFNO": [6.01, ">10"],
                                      "U-net": [0.66, 1.04], "CNextU-net": [0.54, 1.01]},
    "helmholtz_staircase": {"FNO": [0.002, 0.003], "TFNO": [0.011, 0.019],
                            "U-net": [0.057, 0.097], "CNextU-net": [0.110, 0.194]},
    "MHD_64": {"FNO": [1.24, 1.61], "TFNO": [1.25, 1.81],
               "U-net": [1.65, 4.66], "CNextU-net": [1.30, 2.23]},
    "active_matter": {"FNO": [">10", ">10"], "TFNO": [7.52, 4.72],
                      "U-net": [2.53, 2.62], "CNextU-net": [2.11, 2.71]},
    "viscoelastic_instability": {"FNO": [4.11, "—"], "TFNO": [0.93, "—"],
                                 "U-net": [0.89, "—"], "CNextU-net": [0.52, "—"]},
}


def phase_a():
    inv = json.load(open(os.path.join(HERE, "hf_inventory.json")))
    repos = sorted(inv)
    per_repo = {}
    tot = {"data": 0, "other_h5": 0, "all": 0}
    for k in repos:
        splits = collections.Counter()
        sz = collections.defaultdict(int)
        for e in inv[k]:
            p = e["path"]
            tot["all"] += e["size"]
            if p.endswith(".hdf5"):
                if p.startswith("data/"):
                    sp = p.split("/")[1]
                    splits[sp] += 1
                    sz[sp] += e["size"]
                    tot["data"] += e["size"]
                else:
                    tot["other_h5"] += e["size"]
                    sz["other"] += e["size"]
                    splits["other"] += 1
        per_repo[k] = {"files": dict(splits), "bytes": {s: sz[s] for s in sz},
                       "h5_gb": sum(sz[s] for s in ("train", "valid", "test")) / 1e9}
    data_bytes = tot["data"]
    r = {
        "n_repos": len(repos),
        "repos": repos,
        "total_hdf5_data_bytes": data_bytes,
        "total_hdf5_data_TB_decimal": data_bytes / 1e12,
        "total_hdf5_data_TiB": data_bytes / 2**40,
        "total_all_files_TB_decimal": tot["all"] / 1e12,
        "other_non_data_hdf5_bytes": tot["other_h5"],
        "per_repo": per_repo,
        "table4_sum_GB": sum(TABLE4_GB.values()),
        "table4_sum_TB_decimal": sum(TABLE4_GB.values()) / 1000,
        "table4_vs_inventory": {},
        "global_split_byte_ratio": None,
        "min_repo": None, "max_repo": None,
    }
    tr = sum(v["bytes"].get("train", 0) for v in per_repo.values())
    va = sum(v["bytes"].get("valid", 0) for v in per_repo.values())
    te = sum(v["bytes"].get("test", 0) for v in per_repo.values())
    r["global_split_byte_ratio"] = [round(x / (tr + va + te), 4) for x in (tr, va, te)]
    r["global_split_file_counts"] = [
        sum(v["files"].get(s, 0) for v in per_repo.values()) for s in ("train", "valid", "test")]
    sizes = {k: v["bytes"].get("train", 0) + v["bytes"].get("valid", 0) + v["bytes"].get("test", 0)
             for k, v in per_repo.items()}
    r["min_repo"] = [min(sizes, key=sizes.get), sizes[min(sizes, key=sizes.get)] / 1e9]
    r["max_repo"] = [max(sizes, key=sizes.get), sizes[max(sizes, key=sizes.get)] / 1e9]
    # Table 4 sizes vs inventory (map Table 4 names to repo names)
    for tname, gb in TABLE4_GB.items():
        repo = tname if tname in per_repo else ("euler_multi_quadrants_openBC" if tname == "euler_multi_quadrants" else None)
        if repo is None:
            r["table4_vs_inventory"][tname] = {"table4_GB": gb, "inventory_GB": None,
                                                "note": "no such repo in inventory"}
        else:
            inv_gb = per_repo[repo]["h5_gb"]
            r["table4_vs_inventory"][tname] = {
                "table4_GB": gb, "inventory_repo": repo, "inventory_GB": round(inv_gb, 2),
                "rel_diff_pct": round(100 * (inv_gb - gb) / gb, 1)}
    # per-repo split ratios by bytes
    r["per_repo_split_ratio"] = {}
    for k, v in per_repo.items():
        b = v["bytes"]
        s = b.get("train", 0) + b.get("valid", 0) + b.get("test", 0)
        if s:
            r["per_repo_split_ratio"][k] = [round(b.get(x, 0) / s, 4) for x in ("train", "valid", "test")]
    RESULTS["inventory"] = r
    print(f"repos={r['n_repos']}  data hdf5 total={r['total_hdf5_data_TB_decimal']:.3f} TB "
          f"({r['total_hdf5_data_TiB']:.3f} TiB)  all-files={r['total_all_files_TB_decimal']:.3f} TB")
    print(f"Table 4 sum = {r['table4_sum_GB']:.1f} GB = {r['table4_sum_TB_decimal']:.3f} TB")
    print(f"global split bytes train/valid/test = {r['global_split_byte_ratio']}")
    print(f"min repo {r['min_repo']}  max repo {r['max_repo']}")
    return r


# =============================================================================
# Phase B: clio-core manifest
# =============================================================================
def phase_b():
    m = cr.manifest()
    h5 = [r for r in m if r["path"].endswith(".hdf5")]
    by_ds = collections.defaultdict(lambda: {"files": 0, "bytes": 0, "h5": 0, "h5_bytes": 0, "stats": 0})
    for r in m:
        d = r["path"].split("/")[0]
        by_ds[d]["files"] += 1
        by_ds[d]["bytes"] += r["size"]
        if r["path"].endswith(".hdf5"):
            by_ds[d]["h5"] += 1
            by_ds[d]["h5_bytes"] += r["size"]
        else:
            by_ds[d]["stats"] += 1
    r = {"rows": len(m), "total_bytes": sum(r["size"] for r in m),
         "total_GB": sum(r["size"] for r in m) / 1e9, "h5_rows": len(h5),
         "h5_GB": sum(r["size"] for r in h5) / 1e9, "per_dataset": dict(by_ds)}
    # compare with inventory test bytes for the 5 datasets
    inv = json.load(open(os.path.join(HERE, "hf_inventory.json")))
    cmp = {}
    for d in cr.DATASETS:
        itest = sum(e["size"] for e in inv[d] if e["path"].startswith("data/test/") and e["path"].endswith(".hdf5"))
        cmp[d] = {"manifest_h5_bytes": by_ds[d]["h5_bytes"], "inventory_test_h5_bytes": itest,
                  "match": by_ds[d]["h5_bytes"] == itest}
    r["vs_inventory_test"] = cmp
    RESULTS["manifest"] = r
    print(f"manifest rows={r['rows']} (hdf5={r['h5_rows']}) total={r['total_GB']:.3f} GB")
    for d, v in by_ds.items():
        print(f"  {d}: files={v['files']} hdf5={v['h5']} stats={v['stats']} h5={v['h5_bytes']/1e9:.3f} GB"
              f"  inventory-test-match={cmp[d]['match']}")
    return r


# =============================================================================
# Phase C: per-file metadata (attributes, shapes, dtypes) - no bulk reads
# =============================================================================
def phase_c():
    m = cr.manifest()
    files = [r for r in m if r["path"].endswith(".hdf5")]
    out = {}
    for r in files:
        ds, fn = r["path"].split("/")[0], r["path"].split("/")[-1]
        base = cr.file_tag(ds, fn)
        attrs = cr.attributes(base)
        dsets = cr.datasets(ds, fn)
        fields, dims, other = {}, {}, {}
        dtypes = set()
        for t in dsets:
            rel = t.split(fn + "/")[1]
            kind, shp = cr.shape(t)
            dtypes.add(kind)
            fa = cr.attributes(t)
            entry = {"shape": list(shp), "dtype": kind, "attrs": fa}
            if rel.startswith(("t0_fields/", "t1_fields/", "t2_fields/")):
                fields[rel] = entry
            elif rel.startswith("dimensions/"):
                dims[rel] = entry
            else:
                other[rel] = entry
        out[f"{ds}/{fn}"] = {"attrs": attrs, "fields": fields, "dims": dims,
                             "other": other, "dtypes": sorted(dtypes),
                             "manifest_size": r["size"]}
    RESULTS["files"] = out
    # summary per dataset
    summ = {}
    for key, v in out.items():
        ds = key.split("/")[0]
        s = summ.setdefault(ds, {"n_files": 0, "n_traj_test": 0, "dataset_name": set(),
                                 "grid_type": set(), "n_spatial_dims": set(),
                                 "field_shapes": set(), "field_dtypes": set(),
                                 "T": set(), "res": set(), "coord_dtypes": set(),
                                 "sim_params": set(), "all_field_dtypes": set()})
        s["n_files"] += 1
        s["n_traj_test"] += v["attrs"].get("n_trajectories", -1)
        s["dataset_name"].add(v["attrs"].get("dataset_name"))
        s["grid_type"].add(v["attrs"].get("grid_type"))
        s["n_spatial_dims"].add(v["attrs"].get("n_spatial_dims"))
        s["sim_params"].add(tuple(v["attrs"].get("simulation_parameters", [])))
        for rel, e in v["fields"].items():
            shp = e["shape"]
            s["field_shapes"].add((rel, e["dtype"], tuple(shp)))
            s["field_dtypes"].add(e["dtype"])
            s["T"].add(shp[1] if len(shp) >= 2 else None)
            s["res"].add(tuple(shp[2:len(shp) - (shp[-1] if len(shp) > 4 and False else 0)]))
            s["all_field_dtypes"].add(e["dtype"])
        for rel, e in v["dims"].items():
            s["coord_dtypes"].add((rel, e["dtype"]))
    for ds, s in summ.items():
        for k in ("dataset_name", "grid_type", "n_spatial_dims", "field_dtypes", "T", "res",
                  "coord_dtypes", "sim_params", "all_field_dtypes"):
            s[k] = sorted(s[k], key=str)
        print(f"\n{ds}: files={s['n_files']} test_n_traj={s['n_traj_test']} "
              f"name={s['dataset_name']} grid={s['grid_type']} ndim={s['n_spatial_dims']}")
        print(f"  T values={s['T']}  field dtypes={s['all_field_dtypes']}  coord dtypes={s['coord_dtypes']}")
        print(f"  sim_params={s['sim_params']}")
        for x in sorted(s["field_shapes"], key=str):
            print(f"  field {x[0]} {x[1]} {x[2]}")
    RESULTS["files_summary"] = {d: {k: (list(v) if isinstance(v, set) else v) for k, v in s.items()}
                                for d, s in summ.items()}
    # param-vs-filename consistency
    checks = []
    for key, v in out.items():
        ds, fn = key.split("/", 1)
        a = v["attrs"]
        ok = None
        bare = fn[:-5] if fn.endswith(".hdf5") else fn  # strip extension so trailing dots can't leak in
        if ds == "turbulent_radiative_layer_2D":
            m = re.search(r"tcool_([\d.]+)$", bare); ok = abs(a.get("tcool", -1) - float(m.group(1))) < 1e-6
        elif ds == "helmholtz_staircase":
            m = re.search(r"omega_(\d+)$", bare); ok = abs(a.get("omega", -1) - int(m.group(1)) / 100.0) < 5e-4
        elif ds == "MHD_64":
            m = re.search(r"Ma_([\d.]+)_Ms_([\d.]+)$", bare)
            ok = abs(a.get("Ma", -1) - float(m.group(1))) < 1e-6 and abs(a.get("Ms", -1) - float(m.group(2))) < 1e-6
        elif ds == "active_matter":
            m = re.search(r"L_([\d.]+)_zeta_([\d.]+)_alpha_(-?[\d.]+)$", bare)
            ok = (abs(a.get("L", -1) - float(m.group(1))) < 1e-6 and
                  abs(a.get("zeta", -1) - float(m.group(2))) < 1e-6 and
                  abs(a.get("alpha", 0) - float(m.group(3))) < 1e-6)
        elif ds == "viscoelastic_instability":
            ok = (a.get("Re") == 1000 and a.get("Wi") == 50 and abs(a.get("beta", 0) - 0.9) < 1e-9
                  and abs(a.get("epsilon", 0) - 2e-6) < 1e-12 and a.get("Lmax") == 70)
        if ok is not None:
            checks.append({"file": key, "params_match_filename": bool(ok), "attrs": {k: a[k] for k in a if k in ("tcool", "omega", "Ma", "Ms", "L", "zeta", "alpha", "Re", "Wi", "beta", "epsilon", "Lmax")}})
    RESULTS["param_checks"] = checks
    bad = [c for c in checks if not c["params_match_filename"]]
    print(f"\nparam-vs-filename checks: {len(checks)} files, {len(bad)} mismatches")
    for c in bad[:10]:
        print("  MISMATCH", c["file"], c["attrs"])
    return out


# =============================================================================
# Phase D: grid uniformity + time steps (small reads: dimensions/*)
# =============================================================================
def phase_d():
    m = cr.manifest()
    files = [r for r in m if r["path"].endswith(".hdf5")]
    per_ds = collections.defaultdict(lambda: {"coord_max_relstd": 0.0, "dt_relstd_max": 0.0,
                                              "dts": [], "T": [], "time0": set(),
                                              "sample_varying_time": set(), "coord_dtype": set()})
    helm = []
    for r in files:
        ds, fn = r["path"].split("/")[0], r["path"].split("/")[-1]
        s = per_ds[ds]
        for ax in ("x", "y", "z"):
            tag = cr.file_tag(ds, fn, f"dimensions/{ax}")
            if cr.tags(re.escape(tag)) and "description" in cr.blobs(tag):
                c = cr.read_array(tag).astype(np.float64)
                dc = np.diff(c)
                relstd = dc.std() / abs(dc.mean()) if dc.mean() != 0 else 0.0
                s["coord_max_relstd"] = max(s["coord_max_relstd"], relstd)
                s["coord_dtype"].add(str(cr.read_array(tag).dtype))
        ttag = cr.file_tag(ds, fn, "dimensions/time")
        ta = cr.attributes(ttag)
        s["sample_varying_time"].add(ta.get("sample_varying"))
        t = cr.read_array(ttag).astype(np.float64)
        s["T"].append(t.shape[-1])
        if t.ndim == 1:
            s["time_ndim"] = s.get("time_ndim", set()) | {1}
            rows = [t]
        else:  # per-trajectory time axis, e.g. viscoelastic (B, T)
            s["time_ndim"] = s.get("time_ndim", set()) | {t.ndim}
            rows = [t[i] for i in range(t.shape[0])]
        for tr_ in rows:
            s["time0"].add(float(tr_[0]))
            d = np.diff(tr_)
            dt = d.mean()
            relstd = d.std() / abs(dt) if dt else 0.0
            s["dt_relstd_max"] = max(s["dt_relstd_max"], relstd)
            s["dts"].append(float(dt))
        if ds == "helmholtz_staircase":
            omega = cr.attributes(cr.file_tag(ds, fn)).get("omega")
            tr_ = rows[0]
            helm.append({"file": fn, "omega": omega, "dt": float(np.diff(tr_).mean()), "T": int(t.shape[-1]),
                         "span": float(tr_[-1] - tr_[0]), "two_pi_over_omega": 2 * np.pi / omega,
                         "span_matches_period_rel_err": abs((tr_[-1] - tr_[0]) - 2 * np.pi / omega) / (2 * np.pi / omega)})
    out = {}
    for ds, s in per_ds.items():
        out[ds] = {"coord_max_relstd": s["coord_max_relstd"],
                   "dt_relstd_max": s["dt_relstd_max"],
                   "dt_min": min(s["dts"]), "dt_max": max(s["dts"]),
                   "dt_values": sorted(set(round(x, 8) for x in s["dts"])),
                   "T_values": sorted(set(s["T"])), "time0": sorted(s["time0"]),
                   "time_sample_varying_attr": sorted(s["sample_varying_time"], key=str),
                   "time_ndim": sorted(s.get("time_ndim", set())),
                   "coord_dtypes": sorted(s["coord_dtype"])}
        print(f"{ds}: coord max rel-std of spacing={s['coord_max_relstd']:.2e} "
              f"dt in [{min(s['dts']):.6g},{max(s['dts']):.6g}] max rel-std={s['dt_relstd_max']:.2e} "
              f"T={out[ds]['T_values']} t0={out[ds]['time0']} time.sample_varying={out[ds]['time_sample_varying_attr']} "
              f"coord dtypes={out[ds]['coord_dtypes']}")
    RESULTS["grids_time"] = {"per_dataset": out, "helmholtz_period_check": helm}
    for h in helm[:20]:
        print(f"  helmholtz {h['file']}: omega={h['omega']:.5f} dt={h['dt']:.5f} span={h['span']:.4f} "
              f"2pi/omega={h['two_pi_over_omega']:.4f} rel_err={h['span_matches_period_rel_err']:.2e}")
    return out


# =============================================================================
# Phase E: full data pass - NaN scan, stats.yaml quantities, VRMSE accumulators
# =============================================================================
W1 = range(6, 13)   # window "6:12" as 0-based time indices 6..12
W2 = range(13, 31)  # window "13:30" as 0-based time indices 13..30


def phase_e():
    m = cr.manifest()
    files = [r for r in m if r["path"].endswith(".hdf5")]
    # acc[ds][field] = accumulator dict
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
    bytes_read = 0
    t_read0 = time.time()
    nan_files = []
    for r in files:
        ds, fn = r["path"].split("/")[0], r["path"].split("/")[-1]
        for tag in cr.datasets(ds, fn):
            rel = tag.split(fn + "/")[1]
            if not rel.startswith(("t0_fields/", "t1_fields/", "t2_fields/")):
                continue
            fa = cr.attributes(tag)
            A = cr.read_array(tag)
            bytes_read += A.nbytes
            if not np.isfinite(A).all():
                nan_files.append((f"{ds}/{fn}", rel, int((~np.isfinite(A)).sum())))
            ntraj = cr.attributes(cr.file_tag(ds, fn)).get("n_trajectories")
            has_bt = A.ndim >= 3 and A.shape[0] == ntraj  # (B,T,...); stationary fields like helmholtz mask are (W,H)
            a = acc[ds][rel]
            a["shape"] = list(A.shape)
            a["time_varying"] = 1.0 if fa.get("time_varying") else 0.0
            a["sum"] += float(A.sum(dtype=np.float64))
            a["sumsq"] += float((A.astype(np.float64) ** 2).sum())
            a["cnt"] += A.size
            if has_bt and fa.get("time_varying"):
                B, T = A.shape[0], A.shape[1]
                S = A[0, 0].size
                a["S"] = S
                A64 = A.reshape(B, T, S).astype(np.float64)
                A0 = A64[:, 0, :]
                for t in range(1, T):
                    d = A64[:, t, :] - A64[:, t - 1, :]
                    a["dsum"] += float(d.sum())
                    a["dsq"] += float((d * d).sum())
                    a["dn"] += B * S
                    a["se"] += float((d * d).sum())          # one-step persistence sq err
                    m1 = A64[:, t, :].mean(axis=1, keepdims=True)
                    var_t = float(((A64[:, t, :] - m1) ** 2).sum())
                    a["var"] += var_t                          # spatial var of truth at t
                    a["n"] += B
                    if t in W1:
                        dd = A64[:, t, :] - A0
                        a["se_w1"] += float((dd * dd).sum()); a["var_w1"] += var_t; a["n_w1"] += B
                    if t in W2:
                        dd = A64[:, t, :] - A0
                        a["se_w2"] += float((dd * dd).sum()); a["var_w2"] += var_t; a["n_w2"] += B
                del A64
            del A
        if files.index(r) % 10 == 0:
            print(f"  ... {files.index(r)+1}/{len(files)} files, {bytes_read/1e9:.1f} GB read, "
                  f"{time.time()-t_read0:.0f}s")
    read_secs = time.time() - t_read0
    RESULTS["phases"]["E_data_pass"] = {"seconds": round(read_secs, 2),
                                        "logical_bytes_read": bytes_read,
                                        "MB_per_s": bytes_read / 1e6 / read_secs,
                                        "nan_or_inf": nan_files}
    print(f"data pass: {bytes_read/1e9:.2f} GB logical in {read_secs:.0f}s "
          f"({bytes_read/1e6/read_secs:.0f} MB/s), non-finite entries: {nan_files}")
    # VRMSE per dataset
    vrmse = {}
    for ds, fields in acc.items():
        per_field = {}
        for rel, a in fields.items():
            S, n = a.get("S", 0), a.get("n", 0)
            per_field.setdefault(rel, {})
            per_field[rel]["time_varying"] = bool(a.get("time_varying"))
            if n > 0:
                mse = a["se"] / (n * S)
                var = a["var"] / (n * S)
                per_field[rel] = {
                    "one_step_persistence_VRMSE": float(np.sqrt(mse / (var + EPS))),
                    "mean_predictor_VRMSE_sanity": float(np.sqrt(var / (var + EPS))),
                    "time_varying": bool(a["time_varying"]),
                    "n_samples": int(n), "S": int(S),
                }
                if a["n_w1"] > 0:
                    m1 = a["se_w1"] / (a["n_w1"] * S); v1 = a["var_w1"] / (a["n_w1"] * S)
                    per_field[rel]["rollout_w6_12_persistence_VRMSE"] = float(np.sqrt(m1 / (v1 + EPS)))
                    per_field[rel]["n_w1"] = int(a["n_w1"])
                if a["n_w2"] > 0:
                    m2 = a["se_w2"] / (a["n_w2"] * S); v2 = a["var_w2"] / (a["n_w2"] * S)
                    per_field[rel]["rollout_w13_30_persistence_VRMSE"] = float(np.sqrt(m2 / (v2 + EPS)))
                    per_field[rel]["n_w2"] = int(a["n_w2"])
            # stats.yaml quantities
            cnt = a["cnt"]
            mean = a["sum"] / cnt
            rms = np.sqrt(a["sumsq"] / cnt)
            std = np.sqrt(max(a["sumsq"] / cnt - mean * mean, 0.0))
            per_field[rel].update({
                "mean": float(mean), "rms": float(rms), "std": float(std),
                "mean_delta": float(a["dsum"] / a["dn"]) if a["dn"] else None,
                "rms_delta": float(np.sqrt(a["dsq"] / a["dn"])) if a["dn"] else None,
                "std_delta": float(np.sqrt(max(a["dsq"] / a["dn"] - (a["dsum"] / a["dn"]) ** 2, 0))) if a["dn"] else None,
            })
        targets = {k: v for k, v in per_field.items() if v["time_varying"]}
        vrmse[ds] = {
            "per_field": per_field,
            "one_step_mean_over_target_fields": float(np.mean([v["one_step_persistence_VRMSE"] for v in targets.values()])) if targets else None,
            "one_step_pooled": float(np.sqrt(
                sum(a.get("se", 0) for a in fields.values()) /
                (sum(a.get("var", 0) for a in fields.values()) + EPS * sum(a.get("n", 0) * a.get("S", 1) for a in fields.values())))),
            "rollout_w6_12_mean_over_target_fields": float(np.mean([v["rollout_w6_12_persistence_VRMSE"] for v in targets.values() if "rollout_w6_12_persistence_VRMSE" in v])) if any("rollout_w6_12_persistence_VRMSE" in v for v in targets.values()) else None,
            "rollout_w13_30_mean_over_target_fields": float(np.mean([v["rollout_w13_30_persistence_VRMSE"] for v in targets.values() if "rollout_w13_30_persistence_VRMSE" in v])) if any("rollout_w13_30_persistence_VRMSE" in v for v in targets.values()) else None,
            "table2": TABLE2.get(ds), "table3": TABLE3.get(ds),
        }
        print(f"\n{ds}: one-step persistence VRMSE mean-over-fields={vrmse[ds]['one_step_mean_over_target_fields']:.4f} "
              f"pooled={vrmse[ds]['one_step_pooled']:.4f}  Table2={TABLE2.get(ds)}")
        print(f"   rollout 6:12 pers={vrmse[ds]['rollout_w6_12_mean_over_target_fields']}  "
              f"13:30 pers={vrmse[ds]['rollout_w13_30_mean_over_target_fields']}  Table3={TABLE3.get(ds)}")
        for rel, v in sorted(per_field.items()):
            print(f"   {rel}: 1-step={v['one_step_persistence_VRMSE']:.4f} "
                  f"w6:12={v.get('rollout_w6_12_persistence_VRMSE', float('nan')):.4f} "
                  f"w13:30={v.get('rollout_w13_30_persistence_VRMSE', float('nan')):.4f} "
                  f"mean-pred={v['mean_predictor_VRMSE_sanity']:.6f} time_varying={v['time_varying']}")
    RESULTS["vrmse"] = vrmse
    RESULTS["acc"] = {ds: {f: dict(a) for f, a in fields.items()} for ds, fields in acc.items()}
    return acc


# =============================================================================
# Phase F: stats.yaml vs computed-over-test statistics
# =============================================================================
def phase_f(acc):
    out = {}
    for ds in cr.DATASETS:
        b = cr.read_file(ds, "stats.yaml")
        if b is None:
            continue
        st = yaml.safe_load(b.decode())
        cmp = {}
        fields = acc.get(ds, {})
        # map stats field name -> acc key (t0_fields/<name> etc.)
        def find_acc(name):
            for rel in fields:
                if rel.split("/", 1)[1] == name:
                    return rel
            return None
        for stat in ("mean", "std", "rms", "mean_delta", "rms_delta", "std_delta"):
            if stat not in st:
                continue
            for name, val in st[stat].items():
                rel = find_acc(name)
                if rel is None:
                    continue
                a = fields[rel]
                comp = a  # acc has keys sum etc; per_field computed in phase E output
                # recompute from accumulators
                cnt = a["cnt"]
                if stat == "mean":
                    mine = a["sum"] / cnt
                    theirs = np.array(val, dtype=float) if isinstance(val, list) else float(val)
                    mine_arr = np.array(mine)  # scalar; vector fields have component stats
                    # for vector/tensor fields stats.yaml lists components: compare component-wise
                    if isinstance(val, list):
                        shp = fields[rel]["S"]
                        # mean over spatial+time+batch per component
                        # recompute per-component mean from sum? we only kept total sum; skip if vector
                        cmp.setdefault(name, {})[stat] = {"yaml": val, "note": "component-wise; needs per-component sums (not kept)"}
                        continue
                    cmp.setdefault(name, {})[stat] = {"yaml": float(val), "computed_test": float(mine),
                                                      "rel_err_pct": float(100 * abs(mine - val) / abs(val)) if val else None}
                elif stat == "rms":
                    mine = np.sqrt(a["sumsq"] / cnt)
                    if isinstance(val, list):
                        continue
                    cmp.setdefault(name, {})[stat] = {"yaml": float(val), "computed_test": float(mine),
                                                      "rel_err_pct": float(100 * abs(mine - val) / abs(val)) if val else None}
                elif stat == "std":
                    mean = a["sum"] / cnt
                    mine = np.sqrt(max(a["sumsq"] / cnt - mean * mean, 0))
                    if isinstance(val, list):
                        continue
                    cmp.setdefault(name, {})[stat] = {"yaml": float(val), "computed_test": float(mine),
                                                      "rel_err_pct": float(100 * abs(mine - val) / abs(val)) if val else None}
                else:
                    dn = a.get("dn", 0)
                    if dn == 0:
                        continue
                    if stat == "mean_delta":
                        mine = a["dsum"] / dn
                    elif stat == "rms_delta":
                        mine = np.sqrt(a["dsq"] / dn)
                    else:
                        m = a["dsum"] / dn
                        mine = np.sqrt(max(a["dsq"] / dn - m * m, 0))
                    if isinstance(val, list):
                        continue
                    cmp.setdefault(name, {})[stat] = {"yaml": float(val), "computed_test": float(mine),
                                                      "rel_err_pct": float(100 * abs(mine - val) / abs(val)) if val else None}
        out[ds] = cmp
    RESULTS["stats_yaml"] = out
    for ds, cmp in out.items():
        print(f"\n{ds} stats.yaml vs computed-on-test:")
        for name, stats in cmp.items():
            for stat, v in stats.items():
                if "computed_test" in v:
                    print(f"  {name}.{stat}: yaml={v['yaml']:.6g} test={v['computed_test']:.6g} rel_err={v['rel_err_pct']:.1f}%")
    return out


# =============================================================================
# Phase G: Table 1 cross-check from file metadata
# =============================================================================
EXPECTED_T1 = {  # from paper Table 1, for the 5 ingested datasets
    "turbulent_radiative_layer_2D": {"res": (128, 384), "T": 101, "n_traj": 90, "cs": "(x,y)"},
    "helmholtz_staircase": {"res": (1024, 256), "T": 50, "n_traj": 512, "cs": "(x,y)"},
    "viscoelastic_instability": {"res": (512, 512), "T": "variable", "n_traj": 260, "cs": "(x,y)"},
    "active_matter": {"res": (256, 256), "T": 81, "n_traj": 360, "cs": "(x,y)"},
    "MHD_64": {"res": (64, 64, 64), "T": 100, "n_traj": 100, "cs": "(x,y,z)"},  # Table 1 row "MHD": 64^3 and 256^3
}


def phase_g():
    fs = RESULTS["files_summary"]
    checks = []

    def add(dataset, claim, computed, verdict):
        checks.append({"dataset": dataset, "claim": claim, "computed": computed, "verdict": verdict})
        print(f"  {dataset}: {claim} -> computed {computed} [{verdict}]")

    for ds, exp in EXPECTED_T1.items():
        s = fs.get(ds)
        if not s:
            continue
        ndim = s["n_spatial_dims"][0]
        res_set, T_set = set(), set()
        for rel, dt_, shp in s["field_shapes"]:
            shp = tuple(shp)
            if len(shp) >= 2 + ndim and rel.split("/")[0] in ("t0_fields", "t1_fields", "t2_fields"):
                # spatial dims are those between T and the trailing component dims;
                # use scalar (t0) fields for resolution, all fields for T
                T_set.add(shp[1])
                if rel.startswith("t0_fields/") and len(shp) == 2 + ndim:
                    res_set.add(shp[2:])
        res_ok = res_set == {exp["res"]}
        T_ok = (T_set == {exp["T"]}) if exp["T"] != "variable" else (len(T_set) > 1)
        add(ds, f"Table 1 resolution {exp['res']}, n_steps {exp['T']}",
            f"resolutions={sorted(res_set)}, T values={sorted(T_set)}",
            "reproduced" if (res_ok and T_ok) else "MISMATCH")
        test_n = s["n_traj_test"]
        frac = test_n / exp["n_traj"]
        add(ds, f"Table 1 n_traj={exp['n_traj']}; 0.1 split -> ~{0.1*exp['n_traj']:.1f} test trajs",
            f"sum of n_trajectories over test files = {test_n} ({frac*100:.2f}% of {exp['n_traj']})",
            "reproduced" if abs(frac - 0.1) < 0.005 else ("close (rounding)" if abs(frac - 0.1) < 0.02 else "MISMATCH"))
        # field names vs paper's "Fields present in the data"
        names = sorted(rel.split("/", 1)[1] for rel, _, _ in s["field_shapes"])
        add(ds, "field names", f"{names}", "see answer.md")
        # fp32 check
        dts = sorted(set(dt_ for _, dt_, _ in s["field_shapes"]))
        add(ds, "all state fields fp32 (paper Sec. 3 / C: 'single precision fp32')",
            f"field dtypes={dts}", "reproduced" if dts == ["float32"] else "MISMATCH")
    RESULTS["table1_checks"] = checks
    return checks


def main():
    print("verify.py: Well paper verification against clio-core ingested data")
    phase("A_hf_inventory", phase_a)
    phase("B_manifest", phase_b)
    phase("C_file_metadata", phase_c)
    phase("D_grids_time", phase_d)
    acc = phase("E_data_pass", phase_e)
    phase("F_stats_yaml", lambda: phase_f(acc))
    phase("G_table1", phase_g)
    RESULTS["total_seconds"] = round(time.time() - T0, 1)
    with open(os.path.join(HERE, "verification_results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\nDONE in {RESULTS['total_seconds']}s; results -> verification_results.json")


if __name__ == "__main__":
    main()
