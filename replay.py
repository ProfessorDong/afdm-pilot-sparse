"""Execution-provenance check: re-simulate recorded frames with the current code.

For every sweep used by the paper, the first completed trial of each grid point is
re-run with `engine.simulate(cfg, seed)` and its per-receiver results (symbol
errors, block errors, decoded payload bits) are compared with the recorded row.
The simulation is deterministic given its seed (one BLAS thread per worker), so
an exact match shows that the released code reproduces the recorded artifacts.
Writes runs/REPLAY.json.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Config, simulate  # noqa: E402

RUNS = Path(__file__).resolve().parent / "runs"
SWEEPS = ["m_main", "m_two", "m_mismatch", "m_robust", "m_frame", "dev_policy", "dev_policy_two",
          "dev_split", "dev_split_two", "dev_c2p_ref", "dev_c2p_irr", "tune_v2", "tune_v3", "tune_v4",
          "tune_v5", "tune_v6", "m_main_mp", "m_main_lo", "m_cap", "m_cap_p8",
          "dev_spf", "dev_qam_sp", "dev_comb", "dev_excl", "r_main_add", "r_chan", "r_qam",
          "r_nmse", "r_lat", "r_cg",
          # tuning extensions and checks behind the supplement, and the re-runs substituted by make_figures_v2
          "dev_spf_ext", "dev_spf_m", "dev_spf_m8", "dev_qam_sp_ext", "dev_qam_m", "dev_qam_m2",
          "dev_qam_m3", "r_main_spf", "r_ss_main", "r_ss_nmse",
          # held-out diagnostics quoted in Sec. VI-E (superimposed pilot with 16-QAM)
          "diag_qam_sp", "diag_qam_nmse",
          # Table IV counters (re-runs of the evaluated frames) and the periodic-pilot schedule check
          "r_cx", "r_cx_cg", "diag_ptrack_sched",
          # held-out check of the noise variance in the Zheng et al. LMMSE weights after the first iteration,
          # and the re-tuning and re-evaluation that followed (zheng_post.py)
          "dev_zheng_var", "dev_zheng_post_iter", "dev_zheng_post", "dev_zheng_post_k", "dev_zheng_post_kgrid", "dev_zheng_post_kline1", "r_qam_nmse",
          "diag_zheng_frac_post", "diag_zheng_int_post", "r_main_zheng", "r_nmse_zheng"]
FIELDS = ("err", "blerr", "goodbits")


def job(args):
    name, point, cfgd, seed, rec, patch = args
    import engine
    draw = engine._draw_channel
    if patch:                        # the channel patch the spec declares (diag_grid.PATCHES, e.g. integer Doppler)
        from diag_grid import PATCHES
        engine._draw_channel = PATCHES[patch](draw)
    try:
        out = simulate(Config(**cfgd), seed)
    finally:
        engine._draw_channel = draw
    bad = []
    for rx, v in rec.items():
        if not isinstance(v, dict) or "err" not in v:
            continue
        for f in FIELDS:
            if f in v and out.get(rx, {}).get(f) != v[f]:
                bad.append(f"{rx}.{f}")
    return name, point, seed, bad


def main(per_point=1, stride=1, only=None):
    """only: replay these sweeps and merge them into the existing REPLAY.json."""
    assert not only or set(only) <= set(SWEEPS), f"not in SWEEPS: {set(only) - set(SWEEPS)}"
    jobs = []
    for name in SWEEPS:
        if only and name not in only:
            continue
        sp = RUNS / f"{name}.spec.json"
        if not sp.exists():
            continue
        spec = json.load(open(sp))
        base = spec.get("base", {})
        patch = spec.get("patch")
        first = {}
        for line in open(RUNS / f"{name}.jsonl"):
            r = json.loads(line)
            if r.get("ok") and len(first.setdefault(r["point"], [])) < per_point:
                first[r["point"]].append(r)
        for i, g in enumerate(spec["grid"]):
            if i % stride or i not in first:
                continue
            cfgd = {k: (tuple(v) if k == "receivers" else v) for k, v in {**base, **g}.items() if k != "trials"}
            for r in first[i]:
                rec = {k: v for k, v in r.items() if isinstance(v, dict) and "err" in v}
                jobs.append((name, i, cfgd, r["seed"], rec, patch))
    print(f"replaying {len(jobs)} frames", flush=True)
    with Pool(18) as p:
        res = p.map(job, jobs, chunksize=1)
    summary = {}
    if only and (RUNS / "REPLAY.json").exists():
        summary = {k: v for k, v in json.load(open(RUNS / "REPLAY.json")).items() if k not in only}
    for name, point, seed, bad in res:
        s = summary.setdefault(name, {"replayed": 0, "mismatched": []})
        s["replayed"] += 1
        if bad:
            s["mismatched"].append({"point": point, "seed": seed, "fields": bad})
    json.dump(summary, open(RUNS / "REPLAY.json", "w"), indent=1)
    tot = sum(v["replayed"] for v in summary.values())
    mm = sum(len(v["mismatched"]) for v in summary.values())
    print(f"replayed {tot} frames, {mm} mismatches")
    for k, v in summary.items():
        if v["mismatched"]:
            print(k, v["mismatched"][:3])


if __name__ == "__main__":
    main(only=sys.argv[1:] or None)
