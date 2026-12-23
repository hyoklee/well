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
  print('| backend | nodes | up s | stage s | stage GB/s | namespace |')
  print('|---|---|---|---|---|---|')
  for up in (r for r in recs if r['stage'] == 'up'):
    be = up['backend']
    st = next((r for r in recs if r['stage'] == 'stage' and r['backend'] == be), {})
    ns = next((r for r in recs if r['stage'] == 'namespace' and r['backend'] == be), {})
    print(f"| {be} | {up.get('hosts', len(h['hosts']))} | {up['s']} | "
          f"{st.get('s', '-')} | {st.get('GBps', '-')} | "
          f"{'ok' if ns.get('ok') else ('FAIL' if ns else up.get('msg', '-'))} |")
  for r in recs:
    if r['stage'] == 'error':
      print(f"\nerror in {r['backend']}: {r['err']}")
  print('\n| nodes | backend | makespan s (per rep) | median | per-node s (last rep) | read s per node (last rep) | identical |')
  print('|---|---|---|---|---|---|---|')
  order = ['flare', 'filesystem', 'hash', 'shm_hash', 'single_fs', 'shm_single']
  keys = sorted({(r['nodes'], r['backend']) for r in an},
                key=lambda k: (k[0], order.index(k[1]) if k[1] in order else 99))
  for n, m in keys:
    rs = [r for r in an if r['nodes'] == n and r['backend'] == m]
    ms = [r['makespan_s'] for r in rs]
    print(f"| {n} | {m} | {', '.join(f'{x:.1f}' for x in ms)} | "
          f"{statistics.median(ms):.1f} | {rs[-1]['per_node_s']} | "
          f"{[i['read_s'] for i in rs[-1]['inner']]} | "
          f"{all(r['identical'] for r in rs)} |")


if __name__ == '__main__':
  main()
