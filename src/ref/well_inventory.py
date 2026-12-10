#!/usr/bin/env python3
"""List every file of every polymathic-ai Well dataset on Hugging Face with its size.

usage: well_inventory.py > inventory.json
Uses only the public HF tree API (no download).
"""
import json, sys, urllib.request

API = "https://huggingface.co/api/datasets"

def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r), r.headers.get("Link", "")

def tree(repo):
    out, url = [], f"{API}/{repo}/tree/main?recursive=true&expand=false&limit=1000"
    while url:
        page, link = get(url)
        out += [{"path": e["path"], "size": e.get("lfs", {}).get("size", e.get("size", 0))}
                for e in page if e["type"] == "file"]
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return out

repos, _ = get(f"{API}?author=polymathic-ai&limit=200")
inv = {}
for r in sorted(d["id"] for d in repos):
    if r.endswith("LORE-examples"):
        continue
    files = tree(r)
    inv[r.split("/")[1]] = files
    print(r, len(files), round(sum(f["size"] for f in files) / 1e9, 1), "GB", file=sys.stderr)
json.dump(inv, sys.stdout)
