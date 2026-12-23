#!/usr/bin/env python3
"""Uncached /flare vs uncached clio-fs, over several run_well_fs.py jobs whose
plans rotate the shares (e.g. flare:3~0+shm_hash:3~1+flare:3~2), so that
every read is uncached on the node that does it.

usage: cold_fs.py <results.jsonl> ... [--seen <earlier results.jsonl> ...]

For /flare the cost is the analysis makespan. For clio-fs it is end to end:
bringing clio-fs up + staging from /flare + the analysis (teardown left
out). "pos" is the item's place among the job's timed items: the first item
also finds Lustre's server-side cache cold, later ones may not. --seen lists
earlier jobs: a node that ran one of them may still cache the files.
"""
import json
import statistics
import sys


def load(p):
  return [json.loads(l) for l in open(p) if l.strip()]


def main():
  args = sys.argv[1:]
  seen_files = args[args.index('--seen') + 1:] if '--seen' in args else []
  files = args[:args.index('--seen')] if '--seen' in args else args
  seen = set()
  for p in seen_files:
    seen.update(h for r in load(p) if r['stage'] == 'hosts' for h in r['hosts'])
  rows = []
  for p in files:
    recs = load(p)
    hosts = next(r for r in recs if r['stage'] == 'hosts')['hosts']
    reused = sorted(h.split('.')[0] for h in hosts if h in seen)
    job = p.rsplit('_', 1)[-1].split('.')[0]
    pos = 0
    for r in recs:
      if r['stage'] != 'analysis' or '@' in r['backend']:
        continue  # @<GB> items are the warm shm cache runs
      pos += 1
      it = r.get('item')
      up = next((x for x in recs if x['stage'] == 'up' and x.get('item') == it), None)
      st = next((x for x in recs if x['stage'] == 'stage' and x.get('item') == it), None)
      e2e = r['makespan_s'] + (up['s'] + st['s'] if up and st else 0)
      rows.append({'job': job, 'pos': pos, 'backend': r['backend'],
                   'offset': r.get('offset', 0), 'nodes': r['nodes'],
                   'analysis': r['makespan_s'],
                   'up': up['s'] if up else 0, 'stage': st['s'] if st else 0,
                   'e2e': round(e2e, 1),
                   'read': [i['read_s'] for i in r['inner']],
                   'identical': r['identical'], 'reused': reused})
  print('| job | pos | source | offset | up s | stage s | analysis s | total s | read s per node | identical | nodes seen before |')
  print('|---|---|---|---|---|---|---|---|---|---|---|')
  for x in rows:
    print(f"| {x['job']} | {x['pos']} | {x['backend']} | {x['offset']} | "
          f"{x['up']:.1f} | {x['stage']:.1f} | {x['analysis']:.1f} | "
          f"{x['e2e']:.1f} | {x['read']} | {x['identical']} | "
          f"{', '.join(x['reused']) or '-'} |")
  print('\n| source | runs | total s median | min-max | analysis s median | stage s median | total s at pos 1 | total s at pos 2-3 |')
  print('|---|---|---|---|---|---|---|---|')
  for be in dict.fromkeys(x['backend'] for x in rows):
    xs = [x for x in rows if x['backend'] == be]
    t = [x['e2e'] for x in xs]
    p1 = [x['e2e'] for x in xs if x['pos'] == 1]
    p2 = [x['e2e'] for x in xs if x['pos'] > 1]
    f = lambda v: f'{statistics.median(v):.1f} (n={len(v)})' if v else '-'
    print(f"| {be} | {len(xs)} | {statistics.median(t):.1f} | {min(t):.1f}-{max(t):.1f} | "
          f"{statistics.median(x['analysis'] for x in xs):.1f} | "
          f"{statistics.median(x['stage'] for x in xs):.1f} | {f(p1)} | {f(p2)} |")


if __name__ == '__main__':
  main()
