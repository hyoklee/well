"""Read the Well test splits out of clio-core (CTE).

`clio-cae the_well.omni.yaml` range-read each HDF5 file and stats.yaml from
Hugging Face and ingested them under the tag prefix "well/<dataset>":
  well/<dataset>                           blob "manifest": one line per object
                                           (path, size, file_id, member, tag)
  well/<dataset>/stats.yaml                a file stored as bytes: read_bytes(tag)
  well/<dataset>/<file>.hdf5               blob "attributes": the file's root
                                           attributes as JSON (n_trajectories,
                                           dataset_name, grid_type, ...)
  well/<dataset>/<file>.hdf5/<group>       blob "attributes" of an HDF5 group
  well/<dataset>/<file>.hdf5/<group>/<ds>  an HDF5 dataset, e.g.
                                           t0_fields/density, t1_fields/velocity,
                                           dimensions/time: read_array(tag) gives
                                           a numpy array; blob "description" holds
                                           "tensor<dtype, dims...>"; blob
                                           "attributes" its attributes as JSON
Datasets ingested: turbulent_radiative_layer_2D, helmholtz_staircase,
viscoelastic_instability, active_matter, MHD_64 (the data/test/ split only).
Environment: `source ./clio_env.sh` first (clio-core bin/ on PYTHONPATH and
LD_LIBRARY_PATH, CLIO_SERVER_CONF pointing at the runtime config).
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import clio_cte_core_ext as cte

_DTYPES = {"float32": np.float32, "float64": np.float64, "int8": np.int8,
           "int16": np.int16, "int32": np.int32, "int64": np.int64,
           "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
           "uint64": np.uint64, "bool": np.bool_}
_client = None
PREFIX = "well"
DATASETS = ["turbulent_radiative_layer_2D", "helmholtz_staircase",
            "viscoelastic_instability", "active_matter", "MHD_64"]


def connect():
    """Attach to the running clio-core runtime (once per process)."""
    global _client
    if _client is None:
        if not cte.clio_init(cte.RuntimeMode.kClient, False):
            raise RuntimeError("clio_init failed: is the runtime up?")
        if not cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Local()):
            raise RuntimeError("initialize_cte failed")
        _client = cte.get_cte_client()
    return _client


def tags(regex):
    """Tag names matching a full-string regex, e.g. r"well/MHD_64/.*/t1_fields/.*"."""
    return connect().TagQuery(regex, 0, cte.PoolQuery.Local())


def blobs(tag_name):
    """Blob names stored under one tag. (Every cte.Tag needs connect() first:
    building one before the client exists crashes the process.)"""
    connect()
    return list(cte.Tag(tag_name).GetContainedBlobs())


def _blob(tag, name):
    return tag.GetBlob(name, tag.GetBlobSize(name))


def _chunks(tag, threads=4):
    """The chunk_* blobs of a tag concatenated, read by `threads` threads into
    one preallocated buffer (about 3x faster than joining sequential reads)."""
    names = [b for b in tag.GetContainedBlobs() if b.startswith("chunk_")]
    names.sort(key=lambda b: int(b[6:]))
    sizes = [tag.GetBlobSize(b) for b in names]
    offs = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    out = bytearray(int(offs[-1]))
    mv = memoryview(out)

    def get(i):
        mv[offs[i]:offs[i + 1]] = tag.GetBlob(names[i], sizes[i])

    if len(names) <= 2 or threads <= 1:
        for i in range(len(names)):
            get(i)
    else:
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(get, range(len(names))))
    return bytes(out) if len(names) == 1 else out


def manifest(datasets=None):
    """Manifest rows of every ingested dataset: dicts with path ("<dataset>/
    data/test/<file>.hdf5" or "<dataset>/stats.yaml"), size, file_id, member, tag."""
    connect()
    rows = []
    for ds in datasets or DATASETS:
        t = cte.Tag(f"{PREFIX}/{ds}")
        if "manifest" not in t.GetContainedBlobs():
            continue
        for line in _blob(t, "manifest").decode().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            path, size, file_id, member, tag = line.split("\t")
            rows.append(dict(path=f"{ds}/{_relpath(path)}", size=int(size),
                             file_id=int(file_id), member=member, tag=tag))
    return rows


def _relpath(path):
    """A manifest path (the source URL's tail) relative to the dataset repo."""
    m = re.search(r"/resolve/main/(.+)$", path)
    if m:
        return m.group(1)
    name = path.rsplit("/", 1)[-1]
    return f"data/test/{name}" if name.endswith(".hdf5") else name


def file_tag(dataset, filename, dataset_path=""):
    """Tag of an ingested HDF5 file, or of one of its datasets ("t0_fields/density")."""
    t = f"{PREFIX}/{dataset}/{filename}"
    return f"{t}/{dataset_path}" if dataset_path else t


def datasets(dataset, filename):
    """Tags of every HDF5 dataset in one ingested file."""
    base = re.escape(file_tag(dataset, filename))
    return sorted(t for t in tags(base + "/.*") if "description" in blobs(t))


def describe(tag_name):
    """The "description" blob of a dataset tag, e.g. "tensor<float32, 1, 101, 128, 384>"."""
    connect()
    return _blob(cte.Tag(tag_name), "description").decode()


def shape(tag_name):
    """(dtype, shape) of a dataset tag, from its description."""
    m = re.fullmatch(r"tensor<(\w+)((?:, *\d+)*)>", describe(tag_name).strip())
    return m.group(1), tuple(int(x) for x in re.findall(r"\d+", m.group(2)))


def attributes(tag_name):
    """HDF5 attributes stored with a file, group or dataset tag, as a dict ({} if none)."""
    connect()
    t = cte.Tag(tag_name)
    if "attributes" not in t.GetContainedBlobs():
        return {}
    return json.loads(_blob(t, "attributes").decode() or "{}")


def read_array(tag_name):
    """A dataset ingested by the HDF5 assimilator, as a numpy array."""
    connect()
    t = cte.Tag(tag_name)
    kind, shp = shape(tag_name)
    if kind == "vstring":  # variable-length strings, each NUL-terminated
        raw = bytes(_chunks(t))
        items = raw.split(b"\0")[:-1] if raw else []
        return np.array([x.decode("utf-8") for x in items], dtype=object).reshape(shp)
    dtype = np.dtype(kind) if re.fullmatch(r"S\d+", kind) else _DTYPES[kind]
    if 0 in shp:
        return np.zeros(shp, dtype)
    return np.frombuffer(_chunks(t), dtype=dtype).reshape(shp)


def read_bytes(tag_name):
    """A file ingested as binary (stats.yaml), as bytes."""
    connect()
    return bytes(_chunks(cte.Tag(tag_name)))


def read_file(dataset, name):
    """A non-HDF5 file of a dataset ("stats.yaml") as bytes, or None."""
    t = f"{PREFIX}/{dataset}/{name.rsplit('/', 1)[-1]}"
    return read_bytes(t) if tags(re.escape(t)) else None
