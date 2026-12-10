#!/usr/bin/env python3
"""Read the metadata of every Well HDF5 file on Hugging Face without downloading it.

usage: well_headers.py inventory.json > headers.jsonl   [-j THREADS] [--only DATASET ...]

Each file is opened by h5py over HTTP range requests (fsspec), so only the HDF5
object headers, attributes and the small coordinate arrays (time, x, y, z) are
read. One JSON line per file: root attributes (n_trajectories, grid_type,
simulation parameters), dimension lengths and their uniformity, boundary
condition types, and every t0/t1/t2 field with its shape and dtype.
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.request

import fsspec
import h5py
import numpy as np

HF = "https://huggingface.co/datasets/polymathic-ai/{repo}/resolve/main/{path}"


def resolve(url):
    """Follow HF's 302 once; the signed CDN URL serves byte ranges directly."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.geturl()


def val(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return [val(x) for x in v.tolist()] if v.dtype.kind in "SO" else v.tolist()
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


def uniform(a):
    a = np.asarray(a, dtype=np.float64)
    if a.size < 3:
        return True
    d = np.diff(a)
    return bool(np.allclose(d, d[0], rtol=1e-4, atol=1e-6 * max(1.0, abs(d[0]))))


def scan(repo, path, size):
    t0 = time.time()
    url = resolve(HF.format(repo=repo, path=path))
    fs = fsspec.filesystem("http")
    with fs.open(url, "rb", block_size=1 << 20, cache_type="blockcache", size=size) as fh, \
            h5py.File(fh, "r") as f:
        rec = {"repo": repo, "path": path, "size": size,
               "attrs": {k: val(v) for k, v in f.attrs.items()}}
        dims = {}
        if "dimensions" in f:
            g = f["dimensions"]
            rec["spatial_dims"] = val(g.attrs.get("spatial_dims", []))
            for k, d in g.items():
                if isinstance(d, h5py.Dataset):
                    a = d[()]
                    dims[k] = {"shape": list(d.shape), "dtype": str(d.dtype),
                               "sample_varying": val(d.attrs.get("sample_varying")),
                               "uniform": uniform(a[0] if d.attrs.get("sample_varying") and a.ndim > 1 else a),
                               "first": float(np.ravel(a)[0]) if a.size else None,
                               "last": float(np.ravel(a)[-1]) if a.size else None}
        rec["dims"] = dims
        bcs = {}
        if "boundary_conditions" in f:
            for k, g in f["boundary_conditions"].items():
                bcs[k] = {"bc_type": val(g.attrs.get("bc_type")),
                          "associated_dims": val(g.attrs.get("associated_dims"))}
        rec["bcs"] = bcs
        fields = {}
        for grp in ("t0_fields", "t1_fields", "t2_fields"):
            if grp in f:
                for k, d in f[grp].items():
                    fields[f"{grp}/{k}"] = {"shape": list(d.shape), "dtype": str(d.dtype),
                                            "time_varying": val(d.attrs.get("time_varying")),
                                            "sample_varying": val(d.attrs.get("sample_varying")),
                                            "chunks": list(d.chunks) if d.chunks else None,
                                            "compression": d.compression}
        rec["fields"] = fields
        if "scalars" in f:
            rec["scalars"] = {k: val(d[()]) if d.size <= 8 else list(d.shape)
                              for k, d in f["scalars"].items() if isinstance(d, h5py.Dataset)}
    rec["scan_s"] = round(time.time() - t0, 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inventory")
    ap.add_argument("-j", type=int, default=32)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    inv = json.load(open(a.inventory))
    jobs = [(repo, f["path"], f["size"]) for repo, fs in inv.items()
            for f in fs if f["path"].endswith((".hdf5", ".h5"))
            and (not a.only or repo in a.only)]
    print(f"{len(jobs)} files", file=sys.stderr)
    with cf.ThreadPoolExecutor(a.j) as ex:
        futs = {ex.submit(scan, *j): j for j in jobs}
        for n, fu in enumerate(cf.as_completed(futs), 1):
            j = futs[fu]
            try:
                rec = fu.result()
            except Exception as e:  # keep going; the error is part of the record
                rec = {"repo": j[0], "path": j[1], "size": j[2], "error": repr(e)}
            print(json.dumps(rec), flush=True)
            if n % 50 == 0:
                print(f"{n}/{len(jobs)}", file=sys.stderr)


if __name__ == "__main__":
    main()
