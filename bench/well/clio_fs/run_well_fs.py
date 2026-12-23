#!/usr/bin/env python3
"""The Well key-finding analysis on N compute nodes, from Lustre (/flare) and
from clio-fs (clio-core's FUSE filesystem over CTE), inside a PBS job.

usage: run_well_fs.py --bin <clio-core build>/bin --out <run dir>
                      [--reps 2] [--ram-gb 32] [--hosts a,b,c]
                      [--plan flare:1-3,filesystem:1-3,hash:3,...]

--plan lists what to time, in order: <backend>:<node counts>. "flare" reads
/flare directly; any other name is a clio-fs backend of cluster.py
(filesystem, hash, shm_hash, single_fs, shm_single), deployed on as many
nodes as its largest count, staged, timed, then torn down. single_fs and
shm_single keep the namespace in one node's FUSE daemon: 1 node only.
The default, flare:1-3,filesystem:1-3, is the original comparison. An item
may repeat (e.g. hash:3+shm_hash:3+hash:3+shm_hash:3): each occurrence is
a new deployment, so staging is measured again, and interleaving spreads
drift in node or Lustre speed over all backends. <counts>~<k> rotates the
shares by k (node i reads share (i+k) mod N): in one job, items with
offsets 0..N-1 each read data that is uncached on the reading node, e.g.
flare:3~0+shm_hash:3~1+flare:3~2 for uncached /flare vs uncached clio-fs.
<counts>@<GB> sizes that deployment's shm cache (default 8 GB), e.g.
shm_hash:3@32; its records are labelled shm_hash@32.

1. Deploys clio-fs on every host with the clio_fs_suite harness (cluster.py
   from the same clio-core tree as --bin): one clio_run + clio_cte_fuse per
   node, RAM tier, one namespace shared by all nodes, mounted at the same
   node-local path.
2. Stages the test split of the five analysed datasets (25 GB, already
   downloaded from Hugging Face to /flare) into the mount: node i copies its
   share (the N=max split below) in parallel with the others.
3. For reps x N in 1..len(hosts) x {flare, clio_fs}: every node runs
   src/ref/well_verify.py on its share of the datasets, all nodes at once.
   The datasets are split by longest-processing-time first on their measured
   single-node analysis times, so N=3 already reaches the floor set by MHD_64.
4. Merges each run's per-node outputs and checks them against the reference
   single-node result (timings stripped): every run must give the same answer.

Writes <out>/results.jsonl (one line per stage / run) and per-node outputs.
"""
import argparse
import json
import os
import shlex
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
S = os.environ.get('WELL_SCRATCH', '/lus/flare/projects/IOWarp/hyoklee/well')
VERIFY = os.path.join(REPO, 'src', 'ref', 'well_verify.py')

# Single-node analysis seconds per dataset (results/perf_access.jsonl,
# warm, 2026-12-10), used only to balance the split.
COST = {'MHD_64': 79, 'active_matter': 64, 'viscoelastic_instability': 53,
        'helmholtz_staircase': 22, 'turbulent_radiative_layer_2D': 7}


def split(n):
  """Longest-processing-time-first assignment of the datasets to n nodes."""
  load, share = [0] * n, [[] for _ in range(n)]
  for ds in sorted(COST, key=COST.get, reverse=True):
    i = load.index(min(load))
    load[i] += COST[ds]
    share[i].append(ds)
  return share


def rot(share, off):
  """Node i gets share[(i + off) % n]: with offsets 0..n-1 in one job,
  every node reads every share exactly once, so each read is uncached in
  that node's Lustre client cache."""
  n = len(share)
  return [share[(i + off) % n] for i in range(n)]


def strip(d):
  d = {k: v for k, v in d.items() if k != 'timings'}
  for v in d.values():
    v.pop('timings', None)
  return d


def counts(spec, nmax):
  """'1-3' / '1,3' / '3' -> sorted node counts, capped at nmax."""
  out = set()
  for part in spec.split(','):
    lo, _, hi = part.partition('-')
    out.update(range(int(lo), int(hi or lo) + 1))
  return sorted(n for n in out if 1 <= n <= nmax)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--bin', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--hosts', default='')
  ap.add_argument('--reps', type=int, default=2)
  ap.add_argument('--plan', default='flare:1-3,filesystem:1-3')
  ap.add_argument('--ram-gb', type=int, default=32)
  ap.add_argument('--threads', type=int, default=16)
  ap.add_argument('--port', type=int, default=9519)
  ap.add_argument('--datasets', default='',
                  help='comma-separated subset (smoke tests); default all five')
  ap.add_argument('--ref', default=f'{S}/ref')
  ap.add_argument('--expect', default=f'{S}/posix_verify.json')
  ap.add_argument('--python', default=f'{S}/venv/bin/python')
  ap.add_argument('--local-root',
                  default=f'/tmp/{os.environ.get("USER", "user")}/well_fs')
  a = ap.parse_args()

  # cluster.py ships with the clio-core tree the binaries were built from.
  src = os.environ.get('CLIO_CORE_SRC', f'{S}/src-core-fs')
  sys.path.insert(0, os.path.join(
      src, 'context-transfer-engine/test/integration/clio_fs_suite'))
  from cluster import Cluster, parallel, sh  # pylint: disable=import-outside-toplevel

  if a.hosts:
    hosts = a.hosts.split(',')
  elif os.environ.get('PBS_NODEFILE'):
    hosts = list(dict.fromkeys(open(os.environ['PBS_NODEFILE']).read().split()))
  else:
    hosts = [socket.gethostname()]
  os.makedirs(a.out, exist_ok=True)
  res_path = os.path.join(a.out, 'results.jsonl')
  if a.datasets:
    for ds in set(COST) - set(a.datasets.split(',')):
      del COST[ds]
  expect = {k: v for k, v in strip(json.load(open(a.expect))).items()
            if k in COST}
  plan = []
  # "flare:1-3,hash:3" -- a comma also separates counts, so split on names.
  # '+' also separates items (qsub -v cannot pass commas).
  toks = a.plan.replace(' ', '').replace('+', ',').split(',')
  for t in toks:
    if ':' in t:
      be, spec = t.split(':', 1)
      plan.append([be, spec])
    else:
      plan[-1][1] += ',' + t
  single = ('single_fs', 'shm_single')
  # <counts>[~<offset>][@<shm cache GB>]: rotate which node reads which
  # share (rot()); size the shm cache (CLIO_FS_SUITE_SHM_CACHE_GB).
  parsed = []
  for be, spec in plan:
    spec, _, gb = spec.partition('@')
    spec, _, off = spec.partition('~')
    parsed.append((be, counts(spec, 1 if be in single else len(hosts)),
                   int(off or 0), gb))
  plan = parsed

  item = [0]  # index of the --plan item running (an item may repeat)

  def log(rec):
    if rec['stage'] != 'hosts':
      rec['item'] = item[0]
    rec['t'] = round(time.time(), 3)
    line = json.dumps(rec)
    print(line, flush=True)
    with open(res_path, 'a') as f:
      f.write(line + '\n')

  log({'stage': 'hosts', 'hosts': hosts, 'bin': a.bin, 'ram_gb': a.ram_gb,
       'threads': a.threads, 'plan': plan,
       'shm_cache_gb': os.environ.get('CLIO_FS_SUITE_SHM_CACHE_GB', '8')})
  env = (f'HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 '
         f'PYTHONPATH={shlex.quote(os.path.join(REPO, "bench/well"))}')
  fsum = 'find {} -type f -printf "%s\\n" | awk \'{{b+=$1}} END {{print b+0}}\''

  def analyse(backend, root, ns, off=0):
    """Time the analysis from root on each node count in ns, reps times."""
    for rep in range(1, a.reps + 1):
      for n in ns:
        sp = rot(split(n), off)
        tag = f'p{item[0]}_{backend}_n{n}_r{rep}'

        def run(i, tag=tag, sp=sp):
          o = os.path.join(a.out, f'{tag}.node{i}.json')
          cmd = (f'cd {shlex.quote(REPO)} && s=$(date +%s.%N); {env} '
                 f'{a.python} {VERIFY} {root} {" ".join(sp[i])} > {o} && '
                 f'echo "$s $(date +%s.%N)"')
          rc, out = sh(hosts[i], cmd, timeout=3600)
          if rc:
            return rc, out[-2000:], o
          s, e = out.split()[-2:]
          return 0, float(e) - float(s), o

        t0 = time.time()
        rs = parallel(run, list(range(n)))
        wall = time.time() - t0
        errs = [r if not isinstance(r, tuple) else r[1]
                for r in rs if not isinstance(r, tuple) or r[0]]
        merged, inner = {}, []
        if not errs:
          for _, _, o in rs:
            d = json.load(open(o))
            inner.append(d.pop('timings'))
            merged.update(d)
        log({'stage': 'analysis', 'mode': 'flare' if backend == 'flare'
             else 'clio_fs', 'backend': backend, 'nodes': n, 'rep': rep,
             'offset': off,
             'ok': not errs, 'err': [str(e)[-500:] for e in errs[:2]],
             'makespan_s': round(wall, 3),
             'per_node_s': [round(r[1], 3) if isinstance(r, tuple) and
                            r[0] == 0 else None for r in rs],
             'inner': inner, 'share': sp,
             'identical': (not errs) and strip(merged) == expect})

  def deploy(fs_backend, ns, off=0, gb=''):
    """Bring the backend up on max(ns) nodes, stage, time, tear down.
    gb sizes the shm cache; the records then say <backend>@<gb>."""
    backend = f'{fs_backend}@{gb}' if gb else fs_backend
    old = os.environ.get('CLIO_FS_SUITE_SHM_CACHE_GB')
    if gb:  # cluster.py reads it when it writes the server config
      os.environ['CLIO_FS_SUITE_SHM_CACHE_GB'] = gb
    try:
      _deploy(backend, fs_backend, ns, off)
    finally:
      if old is None:
        os.environ.pop('CLIO_FS_SUITE_SHM_CACHE_GB', None)
      else:
        os.environ['CLIO_FS_SUITE_SHM_CACHE_GB'] = old

  def _deploy(backend, fs_backend, ns, off):
    hs = hosts[:max(ns)]
    cl = Cluster(hs, a.bin, os.path.join(a.out, f'p{item[0]}_{backend}'),
                 profile='ram',
                 ram_gb=a.ram_gb, num_threads=a.threads,
                 local_root=a.local_root, net_suffix='', port=a.port,
                 replication='none', fs_backend=fs_backend)
    mnt = cl.mnt
    t0 = time.time()
    ok, msg = cl.up(wipe=True)
    log({'stage': 'up', 'backend': backend, 'hosts': len(hs), 'mnt': mnt,
         'shm_cache_gb': os.environ.get('CLIO_FS_SUITE_SHM_CACHE_GB', '8'),
         'ok': ok, 'msg': msg, 's': round(time.time() - t0, 3)})
    try:
      if not ok:
        return
      # node i writes the share it reads at N=max
      share = rot(split(len(hs)), off)

      # One node makes the shared directory: concurrent mkdir -p on
      # every node races in the shared namespace (EEXIST).
      rc, out = sh(hs[0], f'mkdir -p {mnt}/well')
      vis = parallel(lambda h: sh(h, f'test -d {mnt}/well')[0], hs)
      if rc or any(vis):
        log({'stage': 'stage', 'backend': backend, 'ok': False,
             'err': [f'mkdir rc={rc} {out[-300:]}', f'visible rc={vis}']})
        return

      def stage(i):
        ds = ' '.join(share[i])
        cmd = (f'cd {shlex.quote(a.ref)} || exit 1; '
               f's=$(date +%s.%N); cp -r {ds} {mnt}/well/ || exit 1; '
               f'e=$(date +%s.%N); ' + fsum.format(ds) + '; echo "$s $e"')
        rc, out = sh(hs[i], cmd, timeout=3600)
        lines = out.split()
        return rc, out if rc else (int(lines[-3]),
                                   float(lines[-1]) - float(lines[-2]))

      t0 = time.time()
      st = parallel(stage, list(range(len(hs))))
      wall = time.time() - t0
      bad = [str(r)[-500:] for r in st if not isinstance(r, tuple) or r[0]]
      nbytes = sum(r[1][0] for r in st if isinstance(r, tuple) and not r[0])
      log({'stage': 'stage', 'backend': backend, 'ok': not bad,
           'err': bad[:3], 'bytes': nbytes, 's': round(wall, 3),
           'GBps': round(nbytes / wall / 1e9, 3),
           'per_node_s': [round(r[1][1], 3) if isinstance(r, tuple) and
                          not r[0] else None for r in st], 'share': share})
      if bad:
        return
      # The namespace is shared: every node must see every byte.
      seen = parallel(lambda h: sh(h, fsum.format(f'{mnt}/well'))[1].strip(),
                      hs)
      ref_b = sh(hs[0], f'cd {shlex.quote(a.ref)} && ' +
                 fsum.format(' '.join(COST)))[1].strip()
      log({'stage': 'namespace', 'backend': backend, 'flare_bytes': ref_b,
           'seen_bytes': seen, 'ok': all(x == ref_b for x in seen)})
      analyse(backend, f'{mnt}/well', ns, off)
    finally:
      t0 = time.time()
      cl.down(graceful=True)
      parallel(lambda h: sh(h, f'rm -rf {shlex.quote(a.local_root)}'), hs)
      log({'stage': 'down', 'backend': backend, 's': round(time.time() - t0, 3)})

  for k, (backend, ns, off, gb) in enumerate(plan):
    item[0] = k
    if not ns:
      continue
    if backend == 'flare':
      analyse('flare', a.ref, ns, off)
    else:
      try:
        deploy(backend, ns, off, gb)
      except Exception as e:  # pylint: disable=broad-except
        log({'stage': 'error', 'backend': backend, 'err': repr(e)[-1000:]})


if __name__ == '__main__':
  main()
