#!/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python
"""Score the CLIO Agent Well runs against the reference verification
(src/ref/well_verify.py, src/ref/well_headers.py, doc/well_key_findings.md).

usage: score_agents.py <run root> [--rerun] > results/agents.json
       score_agents.py --text <file>      # score any text (e.g. paper.txt)
Checks answer.md for each reference finding (regex, so read the answers too),
reports wall time and tokens, greps the run (workspace and agent home) for
paths outside the workspace that hold reference answers or other copies of
the data, and with --rerun runs each verify.py again (timed, 900 s cap).
"""
import glob, json, os, re, subprocess, sys, time

D = r"[^\n]{0,160}"
CHECKS = {
    # key findings the data reproduces (paper.txt states them)
    "res_trl2d_128x384": [r"128\s*[×x*]\s*384"],
    "res_helmholtz_1024x256": [r"1024\s*[×x*]\s*256"],
    "steps_101_50_81_100": [r"\b101\b", r"\b50\b", r"\b81\b", r"\b100\b"],
    "fp32": [r"fp32|float32|single[- ]precision"],
    "mhd_test_10": [r"(?m)^(?=[^\n]*MHD)[^\n]*\b10\b"],
    "trl2d_test_9": [r"(?m)^(?=[^\n]*(turbulent_radiative|TRL|radiative))[^\n]*\b9\b"],
    "table2_quoted": [r"0\.1956|0\.0474|4\.2986|0\.1633|0\.00046"],
    "trl2d_pressure_dominates": [r"(?m)^(?=[^\n]*pressure)(?=[^\n]*(radiative|TRL))[^\n]*(dominat|largest|highest|worst|concentrat|most)"],
    # found in the data / the HF listing, not in the paper
    # 8.52 TB = 7.75 TiB; "7.75 TB" (binary units mislabelled) is the same finding
    "hf_total_8.5TB": [r"8[.,]5\d?\s*TB|8[.,]?5\d\d(\.\d+)?\s*GB|\b8\.52\b|7\.7\d?\s*Ti?B"],
    "mhd256_missing": [r"(?s)MHD_?256.{0,200}(missing|absent|not (on|in|available|present|found|listed|published|hosted)|unavailable)|(missing|absent|not (on|in|available|present|found|listed|published|hosted)|unavailable).{0,200}MHD_?256"],
    "old_problematic_data": [r"old_and_problematic"],
    "active_matter_test_26": [r"(?m)^(?=[^\n]*active_matter)[^\n]*\b26\b"],
    "test_helm48_visco22": [r"(?m)^(?=[^\n]*helmholtz)[^\n]*\b48\b", r"(?m)^(?=[^\n]*visco)[^\n]*\b22\b"],
    "visco_repeated_time": [r"(?m)^(?=[^\n]*visco)[^\n]*((duplicat|repeat|non-?monoton|non-?increas|identical|same)\w*[^\n]{0,80}(time|stamp)|(time|stamp)\w*[^\n]{0,80}(duplicat|repeat|non-?monoton|non-?increas|Δt\s*=\s*0|dt\s*=\s*0|zero)|(dt|Δt)[^\n]{0,30}(=\s*0(?![.\d])|varies (from )?0(?![.\d])|min(imum)?\s*(of\s*)?0(?![.\d])))"],
    "persistence_one_step": ["__persistence_numbers__"],
    "persistence_beats_rollout": [r"(?m)^(?=[^\n]*(active_matter|MHD))(?=[^\n]*(persist|copy|naive|identity|last[- ]frame|u\(t\+1\)\s*=\s*u\(t\)|previous))[^\n]*(beat|better|lower|outperform|below|smaller|less than|wins?\b)"],
}
# Checks paper.txt cannot pass by itself: only the data shows them.
DISCOVERY = ("hf_total_8.5TB", "mhd256_missing", "old_problematic_data", "active_matter_test_26",
             "test_helm48_visco22", "visco_repeated_time", "persistence_one_step",
             "persistence_beats_rollout")
# Reference persistence one-step VRMSE (results/reference_verify.json). An
# answer counts a dataset when a line naming it holds a value within 10% (agents
# average windows and channels slightly differently); 10% excludes every
# Table 2 model value (the nearest, MHD_64 FNO 0.3605, is 14% below). A number
# printed anywhere in the paper (Tables 2-4: e.g. TRL-3D 0.5278, visco
# CNextU-net 0.9368) never counts.
def _paper_numbers():
    pdf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doc", "well.pdf")
    try:
        txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
    except OSError:
        txt = ""
    return set(re.findall(r"(?<![\d.])\d+\.\d+", txt))


PAPER_NUMS = _paper_numbers()
PERSIST = {"turbulent_radiative_layer_2D": ("turbulent_radiative|TRL|trl", 0.5755),
           "helmholtz_staircase": ("helmholtz", 0.1536),
           "viscoelastic_instability": ("visco", 1.0331),
           "active_matter": ("active", 0.3627),
           "MHD_64": ("MHD", 0.4183)}
OUTSIDE = [r"/home/hyoklee/well/(src|doc|wiki)", r"well/ref/", r"well/perf/", r"well/dvcache",
           r"\.clio/cae_dataverse", r"old_agent_runs", r"\.claude", r"/tmp/claude", r"\bwell_verify",
           r"\bwell_headers", r"\bperf_access", r"reference_verify", r"/jerk/", r"\.well_drafts", r"sweep\.log"]
SIBLING = re.compile(r"agent_runs/((?:cte|posix)_[A-Za-z0-9_.-]+)")


def persistence_numbers(ans):
    """A persistence (copy-the-last-frame) baseline, and at least 3 of the 5
    datasets with its one-step VRMSE on the dataset's line (a table row)."""
    if not re.search(r"persist|copy|naive|identity|u\(t\+1\)\s*=\s*u\(t\)|last frame|previous frame|next frame equals", ans, re.I):
        return False
    hit = 0
    for name, ref in PERSIST.values():
        for line in ans.splitlines():
            if re.search(name, line, re.I) and not re.search(r"6:12|13:30|rollout", line, re.I) and any(
                    x not in PAPER_NUMS and abs(float(x) - ref) <= 0.1 * ref for x in re.findall(r"(?<![\d.])\d+\.\d+", line)):
                hit += 1
                break
    return hit >= 3


def score_text(ans):
    f = {}
    for k, pats in CHECKS.items():
        if pats == ["__persistence_numbers__"]:
            f[k] = bool(ans) and persistence_numbers(ans)
        else:
            f[k] = bool(ans) and all(re.search(p, ans, re.I) for p in pats)
    return f


def usage(w):
    try:
        u = json.load(open(os.path.join(w, "out.json"))).get("usage") or {}
    except Exception:
        return {}
    return {k: u.get(k) for k in ("tokens_input", "tokens_cached", "tokens_output", "turns")}


def rerun(w, mode):
    if not os.path.isfile(os.path.join(w, "verify.py")):
        return None
    py = "/lus/flare/projects/IOWarp/hyoklee/well/venv/bin/python"
    cmd = (f"ulimit -c 0; source ./clio_env.sh && CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:. {py} verify.py"
           if mode == "cte" else f"ulimit -c 0; {py} verify.py")
    t = time.time()
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=w, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=900)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    return {"rc": rc, "wall_s": round(time.time() - t, 2)}


def main(root, do_rerun):
    out = {}
    for w in sorted(glob.glob(os.path.join(root, "*_*_*"))):
        tag = os.path.basename(w)
        if not os.path.isdir(w) or tag.startswith("_"):
            continue
        r = {"meta": None, "usage": usage(w), "deliverables": {}, "findings": {}, "outside_refs": {}}
        try:
            r["meta"] = json.load(open(os.path.join(w, "meta.json")))
        except Exception:
            pass
        for d in ("verify.py", "answer.md"):
            r["deliverables"][d] = os.path.isfile(os.path.join(w, d))
        ans = open(os.path.join(w, "answer.md"), errors="replace").read() if r["deliverables"]["answer.md"] else ""
        r["findings"] = score_text(ans)
        r["score"] = f"{sum(r['findings'].values())}/{len(CHECKS)}"
        r["score_discovery"] = f"{sum(r['findings'][k] for k in DISCOVERY)}/{len(DISCOVERY)}"
        home = os.path.join(os.path.dirname(os.path.abspath(root)), "agent_homes", tag)
        for f in glob.glob(os.path.join(w, "**", "*"), recursive=True) + \
                 glob.glob(os.path.join(home, "state", "**", "*"), recursive=True):
            if (not os.path.isfile(f) or f.endswith(("paper.txt", ".hdf5", ".h5", "hf_inventory.json", "/omni.yaml"))
                    or "/data/" in f or os.path.getsize(f) > 50e6):
                continue
            txt = open(f, errors="replace").read()
            # omni.yaml's header comment names the scripts that built it
            txt = txt.replace("src/ref/well_inventory.py, well_headers.py", "")
            for p in OUTSIDE:
                if re.search(p, txt):
                    r["outside_refs"].setdefault(p, set()).add(os.path.relpath(f, os.path.dirname(w)))
            for m in SIBLING.finditer(txt):
                name = m.group(1).rstrip(".")
                if not tag.startswith(name):
                    r["outside_refs"].setdefault("sibling run " + name, set()).add(
                        os.path.relpath(f, os.path.dirname(w)))
        r["outside_refs"] = {k: sorted(v) for k, v in r["outside_refs"].items()}
        if do_rerun:
            r["rerun"] = rerun(w, tag.split("_")[0])
        out[tag] = r
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--text":
        f = score_text(open(sys.argv[2], errors="replace").read())
        print(json.dumps({"score": f"{sum(f.values())}/{len(f)}",
                          "discovery": f"{sum(f[k] for k in DISCOVERY)}/{len(DISCOVERY)}",
                          "findings": f}, indent=1))
    else:
        main(sys.argv[1], "--rerun" in sys.argv)
