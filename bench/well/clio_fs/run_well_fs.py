#!/usr/bin/env python3
"""The Well key-finding analysis on N compute nodes, from Lustre (/flare) and
from clio-fs (clio-core's FUSE filesystem over CTE), inside a PBS job.

usage: run_well_fs.py --bin <clio-core build>/bin --out <run dir>
                      [--reps 2] [--ram-gb 32] [--hosts a,b,c]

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


def strip(d):
  d = {k: v for k, v in d.items() if k != 'timings'}
  for v in d.values():
    v.pop('timings', None)
  return d


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--bin', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--hosts', default='')
  ap.add_argument('--reps', type=int, default=2)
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

  def log(rec):
    rec['t'] = round(time.time(), 3)
    line = json.dumps(rec)
    print(line, flush=True)
    with open(res_path, 'a') as f:
      f.write(line + '\n')

  cl = Cluster(hosts, a.bin, a.out, profile='ram', ram_gb=a.ram_gb,
               num_threads=a.threads, local_root=a.local_root, net_suffix='',
               port=a.port,
               replication='none')
  mnt = cl.mnt
  log({'stage': 'hosts', 'hosts': hosts, 'mnt': mnt, 'bin': a.bin,
       'ram_gb': a.ram_gb, 'threads': a.threads})
  t0 = time.time()
  ok, msg = cl.up(wipe=True)
  log({'stage': 'up', 'ok': ok, 'msg': msg, 's': round(time.time() - t0, 3)})
  if not ok:
    cl.down(graceful=False)
    sys.exit(f'clio-fs did not come up: {msg}')

  try:
    # -- stage /flare -> clio-fs, node i writes split(N)[i] ---------------
    share = split(len(hosts))

    def stage(i):
      ds = ' '.join(share[i])
      cmd = (f'mkdir -p {mnt}/well && cd {shlex.quote(a.ref)} && '
             f's=$(date +%s.%N); cp -r {ds} {mnt}/well/ && '
             f'e=$(date +%s.%N); find {ds} -type f -printf "%s\\n" | '
             f'awk \'{{b+=$1}} END {{print b+0}}\'; '
             f'echo "$s $e"')
      rc, out = sh(hosts[i], cmd, timeout=3600)
      lines = out.split()
      return rc, out if rc else (int(lines[-3]), float(lines[-1]) - float(lines[-2]))

    t0 = time.time()
    st = parallel(stage, list(range(len(hosts))))
    wall = time.time() - t0
    bad = [str(r) for r in st if not isinstance(r, tuple) or r[0] != 0]
    nbytes = sum(r[1][0] for r in st if isinstance(r, tuple) and r[0] == 0)
    log({'stage': 'stage', 'ok': not bad, 'err': bad[:3], 'bytes': nbytes,
         's': round(wall, 3), 'GBps': round(nbytes / wall / 1e9, 3),
         'per_node_s': [round(r[1][1], 3) if isinstance(r, tuple) and
                        r[0] == 0 else None for r in st],
         'share': share})
    if bad:
      raise RuntimeError(f'staging failed: {bad[:3]}')
    # The namespace is shared: every node must see every byte.
    fsum = 'find {} -type f -printf "%s\\n" | awk \'{{b+=$1}} END {{print b+0}}\''
    seen = parallel(lambda h: sh(h, fsum.format(f'{mnt}/well'))[1].strip(),
                    hosts)
    ref_b = sh(hosts[0], f'cd {shlex.quote(a.ref)} && ' +
               fsum.format(' '.join(COST)))[1].strip()
    log({'stage': 'namespace', 'flare_bytes': ref_b, 'seen_bytes': seen,
         'ok': all(s == ref_b for s in seen)})

    # -- analysis matrix ---------------------------------------------------
    env = (f'HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 '
           f'PYTHONPATH={shlex.quote(os.path.join(REPO, "bench/well"))}')
    for rep in range(1, a.reps + 1):
      for n in range(1, len(hosts) + 1):
        sp = split(n)
        for mode, root in (('flare', a.ref), ('clio_fs', f'{mnt}/well')):
          tag = f'{mode}_n{n}_r{rep}'

          def run(i, tag=tag, root=root, sp=sp):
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
          log({'stage': 'analysis', 'mode': mode, 'nodes': n, 'rep': rep,
               'ok': not errs, 'err': [str(e)[-500:] for e in errs[:2]],
               'makespan_s': round(wall, 3),
               'per_node_s': [round(r[1], 3) if isinstance(r, tuple) and
                              r[0] == 0 else None for r in rs],
               'inner': inner, 'share': sp,
               'identical': (not errs) and strip(merged) == expect})
  finally:
    t0 = time.time()
    cl.down(graceful=True)
    parallel(lambda h: sh(h, f'rm -rf {shlex.quote(a.local_root)}'), hosts)
    log({'stage': 'down', 's': round(time.time() - t0, 3)})


if __name__ == '__main__':
  main()
