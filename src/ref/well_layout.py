#!/usr/bin/env python3
"""Compare the Well on Hugging Face with the paper's Tables 1 and 4 and the
"15 TB / 16 datasets / 0.8-0.1-0.1 / fp32 / uniform grids" claims.

usage: well_layout.py inventory.json headers.jsonl > layout.json
inventory.json from well_inventory.py, headers.jsonl from well_headers.py.
"""
import collections
import json
import sys

# Table 1: resolution, n_steps, n_traj (all splits); Table 4: size in GB.
TABLE1 = {
    "acoustic_scattering": ("256x256", 100, 8000),
    "active_matter": ("256x256", 81, 360),
    "convective_envelope_rsg": ("256x128x256", 100, 29),
    "euler_multi_quadrants": ("512x512", 100, 10000),
    "gray_scott_reaction_diffusion": ("128x128", 1001, 1200),
    "helmholtz_staircase": ("1024x256", 50, 512),
    "MHD_64": ("64x64x64", 100, 100),
    "planetswe": ("256x512", 1008, 120),
    "post_neutron_star_merger": ("192x128x66", 181, 8),
    "rayleigh_benard": ("512x128", 200, 1750),
    "rayleigh_taylor_instability": ("128x128x128", 120, 45),
    "shear_flow": ("256x512", 200, 1120),
    "supernova_explosion": ("64x64x64 and 128x128x128", 59, 1000),
    "turbulence_gravity_cooling": ("64x64x64", 50, 2700),
    "turbulent_radiative_layer_2D": ("128x384", 101, 90),
    "turbulent_radiative_layer_3D": ("128x128x256", 101, 90),
    "viscoelastic_instability": ("512x512", None, 260),
}
TABLE4_GB = {
    "acoustic_scattering_discontinuous": 157, "acoustic_scattering_inclusions": 283,
    "acoustic_scattering_maze": 311, "active_matter": 51.3, "convective_envelope_rsg": 570,
    "euler_multi_quadrants": 5170, "helmholtz_staircase": 52, "MHD_256": 4580, "MHD_64": 72,
    "gray_scott_reaction_diffusion": 154, "planetswe": 186, "post_neutron_star_merger": 110,
    "rayleigh_benard": 358, "rayleigh_taylor_instability": 256, "shear_flow": 547,
    "supernova_explosion_128": 754, "supernova_explosion_64": 268,
    "turbulence_gravity_cooling": 829, "turbulent_radiative_layer_2D": 6.9,
    "turbulent_radiative_layer_3D": 745, "viscoelastic_instability": 66,
}
# HF repository -> Table 1 row
ROW = {"acoustic_scattering_discontinuous": "acoustic_scattering",
       "acoustic_scattering_inclusions": "acoustic_scattering",
       "acoustic_scattering_maze": "acoustic_scattering",
       "euler_multi_quadrants_openBC": "euler_multi_quadrants",
       "supernova_explosion_64": "supernova_explosion",
       "supernova_explosion_128": "supernova_explosion"}


def main(inv_path, hdr_path):
    inv = json.load(open(inv_path))
    repos = {}
    for repo, files in inv.items():
        repos[repo] = {
            "bytes": sum(f["size"] for f in files),
            "hdf5_files": sum(f["path"].endswith((".hdf5", ".h5")) for f in files),
            "old_and_problematic_files": [f["path"] for f in files if "old_and_problematic" in f["path"]],
            "table4_gb": TABLE4_GB.get(repo, TABLE4_GB.get(repo.replace("_openBC", ""))),
        }
    agg = collections.defaultdict(lambda: {"traj": collections.Counter(), "steps": set(), "res": set(),
                                           "dtypes": set(), "attr_mismatch": [], "bc": set()})
    for line in open(hdr_path):
        r = json.loads(line)
        if "error" in r or "old_and_problematic" in r["path"]:
            continue
        a = agg[r["repo"]]
        split = r["path"].split("/")[-2]
        tv = [v for k, v in r["fields"].items() if v["time_varying"]]
        f = next((v for k, v in r["fields"].items() if k.startswith("t0") and v["time_varying"]), tv[0])
        nsd = r["attrs"].get("n_spatial_dims")
        a["traj"][split] += f["shape"][0]
        a["steps"].add(f["shape"][1])
        a["res"].add("x".join(map(str, f["shape"][2:2 + nsd])))
        a["dtypes"] |= {v["dtype"] for v in r["fields"].values()}
        a["bc"] |= {v["bc_type"] for v in r["bcs"].values()}
        if r["attrs"].get("n_trajectories") != f["shape"][0]:
            a["attr_mismatch"].append({"file": r["path"], "n_trajectories_attr": r["attrs"].get("n_trajectories"),
                                       "field_trajectories": f["shape"][0]})
    for repo, a in agg.items():
        tot = sum(a["traj"].values())
        row = ROW.get(repo, repo)
        repos[repo].update({
            "table1_row": row, "table1": TABLE1.get(row),
            "trajectories": dict(a["traj"]), "trajectories_total": tot,
            "split": {s: round(a["traj"][s] / tot, 3) for s in ("train", "valid", "test")},
            "steps": sorted(a["steps"]), "resolution": sorted(a["res"]), "dtypes": sorted(a["dtypes"]),
            "bc_types": sorted(a["bc"]),
            "n_trajectories_attr_mismatches": len(a["attr_mismatch"]),
            "n_trajectories_attr_examples": a["attr_mismatch"][:3],
        })
    # Table 1 rows summed over their repositories
    rows = collections.defaultdict(lambda: {"repos": [], "trajectories": 0, "steps": set()})
    for repo, v in repos.items():
        if "table1_row" in v:
            x = rows[v["table1_row"]]
            x["repos"].append(repo)
            x["trajectories"] += v["trajectories_total"]
            x["steps"] |= set(v["steps"])
    table1 = {k: {"repos": sorted(v["repos"]), "trajectories": v["trajectories"],
                  "steps": sorted(v["steps"]), "paper": TABLE1.get(k)} for k, v in sorted(rows.items())}
    total = sum(v["bytes"] for v in repos.values())
    out = {
        "repos": len(repos), "total_bytes": total, "total_TB": round(total / 1e12, 2),
        "paper_total_TB": 15, "table4_total_GB": round(sum(TABLE4_GB.values()), 1),
        "table4_datasets_missing_on_hf": sorted(set(TABLE4_GB) - set(repos) - {"euler_multi_quadrants"}) +
        (["euler_multi_quadrants (periodic b.c.)"] if "euler_multi_quadrants" not in repos else []),
        "table1_vs_hf": table1, "per_repo": dict(sorted(repos.items())),
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
