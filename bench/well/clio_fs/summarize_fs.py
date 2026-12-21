#!/usr/bin/env python3
"""Markdown summary of a run_well_fs.py results.jsonl.

usage: summarize_fs.py <results.jsonl>
"""
import json
import statistics
import sys


def main():
  recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
  by = {r['stage']: r for r in recs if r['stage'] != 'analysis'}
  an = [r for r in recs if r['stage'] == 'analysis']
  h = by['hosts']
  print(f"Nodes: {len(h['hosts'])} ({', '.join(x.split('.')[0] for x in h['hosts'])}); "
        f"clio-fs RAM tier {h['ram_gb']} GB/node, {h['threads']} runtime threads.\n")
  print(f"- clio-fs up: {by['up']['s']} s")
  st = by['stage']
  print(f"- Stage /flare -> clio-fs: {st['bytes'] / 1e9:.2f} GB in {st['s']} s "
        f"({st['GBps']} GB/s aggregate; per node {st['per_node_s']} s)")
  ns = by['namespace']
  print(f"- Shared namespace: every node sees {ns['seen_bytes'][0]} bytes "
        f"(/flare {ns['flare_bytes']}): {'ok' if ns['ok'] else 'MISMATCH'}\n")
  print('| nodes | mode | makespan s (per rep) | median | per-node s (last rep) | identical |')
  print('|---|---|---|---|---|---|')
  keys = sorted({(r['nodes'], r['mode']) for r in an},
                key=lambda k: (k[0], k[1] != 'flare'))
  for n, m in keys:
    rs = [r for r in an if r['nodes'] == n and r['mode'] == m]
    ms = [r['makespan_s'] for r in rs]
    print(f"| {n} | {m} | {', '.join(f'{x:.1f}' for x in ms)} | "
          f"{statistics.median(ms):.1f} | {rs[-1]['per_node_s']} | "
          f"{all(r['identical'] for r in rs)} |")


if __name__ == '__main__':
  main()
