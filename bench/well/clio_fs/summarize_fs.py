#!/usr/bin/env python3
"""Markdown summary of a run_well_fs.py results.jsonl.

usage: summarize_fs.py <results.jsonl>
"""
import json
import statistics
import sys


def main():
  recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
  for r in recs:  # runs before --plan: one 'filesystem' deployment
    if r['stage'] != 'hosts':
      r.setdefault('backend', 'flare' if r.get('mode') == 'flare' else 'filesystem')
  h = next(r for r in recs if r['stage'] == 'hosts')
  an = [r for r in recs if r['stage'] == 'analysis']
  print(f"Nodes: {len(h['hosts'])} ({', '.join(x.split('.')[0] for x in h['hosts'])}); "
        f"clio-fs RAM tier {h['ram_gb']} GB/node, {h['threads']} runtime threads, "
        f"shm cache {h.get('shm_cache_gb', '8')} GB.\n")
  # A deployment is one plan item ('item'); older runs had one per backend.
  key = lambda r: r.get('item', r['backend'])
  deps = {}
  for up in (r for r in recs if r['stage'] == 'up'):
    st = next((r for r in recs if r['stage'] == 'stage' and key(r) == key(up)), {})
    ns = next((r for r in recs if r['stage'] == 'namespace' and key(r) == key(up)), {})
    deps.setdefault(up['backend'], []).append((up, st, ns))

  def status(up, st, ns):
    if not up.get('ok', True):
      return 'mount failed'
    if not st.get('ok'):
      return 'stage failed'
    return 'ok' if ns.get('ok') else 'namespace mismatch'
  print('| backend | nodes | deployments | up s | stage s | stage GB/s (each) | median GB/s | status (each) |')
  print('|---|---|---|---|---|---|---|---|')
  for be, ds in deps.items():
    gb = [st['GBps'] for _, st, _ in ds if st.get('ok')]
    print(f"| {be} | {ds[0][0].get('hosts', len(h['hosts']))} | {len(ds)} | "
          f"{', '.join(str(u['s']) for u, _, _ in ds)} | "
          f"{', '.join(str(st.get('s', '-')) for _, st, _ in ds)} | "
          f"{', '.join(str(x) for x in gb) or '-'} | "
          f"{round(statistics.median(gb), 3) if gb else '-'} | "
          f"{'; '.join(status(*d) for d in ds)} |")
  for r in recs:
    if r['stage'] == 'error':
      print(f"\nerror in {r['backend']}: {r['err']}")
  print('\n| nodes | backend | runs | makespan s (each) | median | min-max | median read s per node | identical |')
  print('|---|---|---|---|---|---|---|---|')
  order = ['flare', 'filesystem', 'hash', 'shm_hash', 'single_fs', 'shm_single']
  keys = sorted({(r['nodes'], r['backend']) for r in an},
                key=lambda k: (k[0], order.index(k[1]) if k[1] in order else 99))
  for n, m in keys:
    rs = [r for r in an if r['nodes'] == n and r['backend'] == m]
    ms = [r['makespan_s'] for r in rs]
    reads = [round(statistics.median(r['inner'][i]['read_s'] for r in rs), 1)
             for i in range(n)]
    print(f"| {n} | {m} | {len(ms)} | {', '.join(f'{x:.1f}' for x in ms)} | "
          f"{statistics.median(ms):.1f} | {min(ms):.1f}-{max(ms):.1f} | "
          f"{reads} | {all(r['identical'] for r in rs)} |")


if __name__ == '__main__':
  main()
