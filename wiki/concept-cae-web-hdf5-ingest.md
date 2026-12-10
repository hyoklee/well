# Concept: CAE ingest of web HDF5 files (Hugging Face → clio-core)

**Path.** An OMNI transfer goes from `https://…/x.hdf5` to `iowarp::<prefix>`
(format `hdf5`):
1. `HttpFileAssimilator` hands it to `DataverseFileAssimilator`, which treats
   the URL as a one-file "web" dataset.
2. The stager (`dataverse_fetch.cc`) follows HF's 302 to the CDN, then fetches
   the file with parallel ranged GETs into `CAE_DATAVERSE_CACHE/<web:…>/`.
3. The HDF5 assimilator turns each HDF5 dataset into a tag
   `<prefix>/<file>/<group>/<name>`, with blobs `chunk_N`, `description` and
   `attributes`. The file's root attributes go on `<prefix>/<file>`.
4. The prefix tag gets a `manifest` blob (path, size, file_id, member, tag).

Code: `context-assimilation-engine/core/src/factory/{http_file_assimilator,
dataverse_file_assimilator,dataverse_fetch,hdf5_file_assimilator}.cc` in
clio-core.

## What it took for the Well (clio-core `dev` 4609d1507)

1. **HDF5 strings** (`fix/cae-hdf5-strings`, hyoklee/core, from
   [jerk](https://github.com/hyoklee/jerk); not merged upstream yet). The Well
   files carry variable-length string attributes (`simulation_parameters`,
   `bc_type`, `spatial_dims`).
2. **Manifest of a shared prefix** (`fix/cae-manifest-merge`, aeb4ec822).
   - The bug: with one transfer per file into `well/<ds>`, each transfer wrote
     only its own rows at offset 0. A put does not shrink a blob, so the last,
     shorter manifest (stats.yaml) left the tail of the previous one. The
     manifest of MHD_64 listed 1 file plus garbage.
   - The fix: read, merge (other sources' rows kept, this source's replaced),
     delete, then write.
   - Tests: `MergeDataverseManifest()` has a unit test, and
     `web_ingest_shared_prefix_manifest` fails without the fix.
3. **HTTP tuning.**
   - The defaults (64 MB parts, 8 streams per file) give a 277 MB file only 5
     streams, at about 15 MB/s each from a cold HF CDN.
   - `CAE_HTTP_PART_MB=16 CAE_HTTP_STREAMS=32` (in
     [../bench/well/clio_env.sh](../bench/well/clio_env.sh); the runtime does
     the fetches, so it must be started with them) cut the cold ingest of the
     68 files from **621 s to 206 s**.
4. **Parallel prefetch** (`feat/cae-omni-prefetch`). `ParseOmni` runs
   transfers strictly in order, so 68 files download one at a time while curl
   fetches 8 at once. Before that loop, `ParseOmni` now stages the distinct
   web sources of `iowarp::` transfers `CAE_OMNI_PREFETCH_JOBS` (default 4)
   at a time. Each transfer then finds its file already staged and only
   assimilates it. See
   [concept-clio-core-performance.md](concept-clio-core-performance.md).
5. **Asynchronous note.** `clio-cae` on `dev` prints "assimilation is
   ASYNCHRONOUS", but it returns only after `ParseOmni` has finished every
   transfer. Its wall time is therefore the ingest time (checked against the
   runtime log's "ingested" lines).

## Reading it back
[../bench/well/cte_read.py](../bench/well/cte_read.py) provides
`manifest()`, `datasets()`, `shape()`, `read_array()`, `attributes()` and
`read_file()`.
- A dataset is read by concatenating its `chunk_N` blobs (1.5 MB each).
- Four reader threads into one preallocated buffer reach about 3.4 GB/s,
  against 1.0 GB/s for a sequential `b"".join`.
- Every `cte.Tag` must be created after `connect()`; before, the process
  segfaults (and dumps a 19 GB core, see
  [concept-home-quota.md](concept-home-quota.md)).
