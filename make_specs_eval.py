"""Evaluation sweep specifications (evaluation seeds only).

Every configuration chosen by tuning comes from held-out data (pick_v3/pick_v4 outputs and
specs/m_main.json); this script only assembles the specs. Usage:
    python make_specs_eval.py name [name ...]
Seed families: 1 (paired with m_main), 60001 (channel models), 70001 (16-QAM). r_ss re-runs one receiver on
the frames of m_main and r_nmse.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPECS, RUNS = ROOT / "specs", ROOT / "runs"
BASE = {"B": 16, "Bp": 1, "coded": True, "decision": "decoded", "P_max": 8, "frac_delay": True, "reacq_every": 4}
TUNE = (4, 8, 12, 16, 20)


def nearest(s):
    return min(TUNE, key=lambda t: (abs(t - s), t))


def main_points():
    """The Bp = 1 points of m_main: SNR, trials and the tuned superimposed-pilot settings."""
    m = json.load(open(SPECS / "m_main.json"))
    return [g for g in m["grid"] if g.get("Bp") == 1 and "ofdm" in g]


def dump(name, spec):
    spec["name"] = name
    json.dump(spec, open(SPECS / f"{name}.json", "w"), indent=1)
    n = sum(g.get("trials", spec["trials"]) for g in spec["grid"])
    print(f"{name}: {len(spec['grid'])} points, {n} frames")


def r_chan():
    g = []
    for a in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        g.append({"snr_db": 12, "channel": "cluster", "asa_deg": a, "receivers": ["genie", "track", "conv-da", "ptrack4"]})
        g.append({"snr_db": 12, "channel": "cluster", "asa_deg": a, "window": 4, "receivers": ["track"]})
    for m in "abcde":
        g.append({"snr_db": 12, "channel": "cdl-" + m, "receivers": ["genie", "track", "conv-da", "ptrack4"]})
        g.append({"snr_db": 12, "channel": "cdl-" + m, "window": 4, "receivers": ["track"]})
    for d in (50.0, 10.0, 2.0):
        g.append({"snr_db": 12, "channel": "hst", "hst_dmin": d, "receivers": ["genie", "track", "conv-da", "ptrack4"]})
        g.append({"snr_db": 12, "channel": "hst", "hst_dmin": d, "model_rho": True, "receivers": ["track"]})
        g.append({"snr_db": 12, "channel": "hst", "hst_dmin": d, "window": 6, "receivers": ["track"]})
    for f in (0.25, 0.5):
        g.append({"snr_db": 12, "die_frac": f, "receivers": ["genie", "track", "conv-da", "ptrack4"]})
        g.append({"snr_db": 12, "die_frac": f, "window": 6, "receivers": ["track"]})
        g.append({"snr_db": 12, "die_frac": f, "window": 8, "reacq_every": 1, "receivers": ["track"]})
    dump("r_chan", {"trials": 100, "procs": 18, "seed0": 60001, "seed_by": "snr", "base": BASE, "grid": g})


def r_cg():
    """Matrix-free CG detector on the m_main channels (first 200 frames of 8, 12, 16 dB)."""
    g = []
    for s in (8, 12, 16):
        for k in (4, 8, 16, 32):
            g.append({"snr_db": s, "det": "cg", "cg_iters": k, "receivers": ["track"] + (["genie-cg"] if k == 16 else [])})
    dump("r_cg", {"trials": 200, "procs": 18, "seed0": 1, "seed_by": "snr", "base": BASE, "grid": g})


def r_lat():
    """Throughput versus acquisition latency at 8, 12 and 16 dB on the m_main channels: the
    superimposed pilot in every block with K = 1..16 acquisition blocks and in the first K blocks,
    each K with its held-out best (eps, M) (pick_v4.json, 'latency')."""
    L = json.load(open(RUNS / "pick_v4.json"))["latency"]
    g = []
    for s in (8, 12, 16):
        for K, c in L["all"][str(s)].items():
            g.append({"snr_db": s, "spt_eps": c["eps"], "spt_M": c["M"], "receivers": [f"sp-track{K}"]})
        for K, c in L.get("first", {}).get(str(s), {}).items():
            g.append({"snr_db": s, "spf_eps": c["eps"], "spf_M": c["M"], "receivers": [f"spf-track{K}"]})
    dump("r_lat", {"trials": 200, "procs": 18, "seed0": 1, "seed_by": "snr", "base": BASE, "grid": g})


def r_main_add():
    """New receivers on the m_main channels (same seeds, trials and SNRs): first-block superimposed
    pilot (held-out pick), perfect CSI on both superimposed frames, overhead-matched OFDM comb, and
    the published superimposed-pilot estimator (held-out pick)."""
    P = json.load(open(RUNS / "pick_v4.json"))
    g = []
    for m in main_points():
        s = m["snr_db"]
        f, z = P["spf"][str(nearest(s))], P["zheng"][str(nearest(s))]
        g.append({"snr_db": s, "trials": m["trials"], "spt_eps": m["spt_eps"], "spt_M": m.get("spt_M", 1),
                  "spf_eps": f["spf_eps"], "spf_K": f["spf_K"], "spf_M": f["spf_M"],
                  "receivers": ["genie-sp", "spf-track", "genie-spf-track", "ofdm-comb", "genie-ofdm-comb"]})
        g.append({"snr_db": s, "trials": 200, "zh_eps": z["zh_eps"], "zh_M": z["zh_M"], "zh_iters": P["zheng"]["zh_iters"],
                  "receivers": ["zheng"]})
    dump("r_main_add", {"trials": 200, "procs": 18, "seed0": 1, "seed_by": "snr", "base": BASE, "grid": g})


def r_nmse():
    """Channel NMSE of every estimator (first 100 frames of the m_main channels, six SNRs)."""
    P = json.load(open(RUNS / "pick_v4.json"))
    pts = {m["snr_db"]: m for m in main_points()}
    g = []
    for s in (0, 4, 8, 12, 16, 20):
        m, f, z = pts[s], P["spf"][str(nearest(s))], P["zheng"][str(nearest(s))]
        g.append({"snr_db": s, "nmse": True,
                  **{k: m[k] for k in ("sp_eps", "sp_iters", "spt_eps", "sp_acq_blocks") if k in m},
                  "sp_M": m.get("sp_M", 1), "spt_M": m.get("spt_M", 1),
                  "spf_eps": f["spf_eps"], "spf_K": f["spf_K"], "spf_M": f["spf_M"], "zh_eps": z["zh_eps"], "zh_M": z["zh_M"], "zh_iters": P["zheng"]["zh_iters"],
                  "receivers": ["conv", "conv-da", "sp", "zheng", "sp-track", "track", "ptrack4", "spf-track", "ofdm-comb"]})
    dump("r_nmse", {"trials": 100, "procs": 18, "seed0": 1, "seed_by": "snr", "base": BASE, "grid": g})


def r_qam():
    """16-QAM on its own channels (seed family 70001); superimposed pilots with the held-out
    16-QAM picks (pick_v4.json, 'qam'), nearest tuning SNR."""
    Q = json.load(open(RUNS / "pick_v4.json"))["qam"]
    tunes = sorted(int(x) for x in Q["all"])
    near = lambda s: str(min(tunes, key=lambda t: (abs(t - s), t)))
    g = []
    for s in (8, 10, 12, 14, 16, 18, 20, 24):
        a, f = Q["all"][near(s)], Q["first"][near(s)]
        g.append({"snr_db": s, "mod": "16qam", "spt_eps": a["eps"], "spt_M": a["M"], "sp_acq_blocks": a["K"],
                  "spf_eps": f["eps"], "spf_K": f["K"], "spf_M": f["M"],
                  "receivers": ["genie", "track", "conv-da", "genie-conv", "ptrack4", "sp-track", "spf-track"]})
    dump("r_qam", {"trials": 150, "procs": 18, "seed0": 70001, "seed_by": "snr", "base": BASE, "grid": g})


def r_main_spf():
    """Re-run of the first-block superimposed pilot and its perfect-CSI reference on the r_main_add channels
    (same seeds and trials), at the SNRs whose held-out pick changed after r_main_add ran (pilot-chirp check:
    dev_spf_m, dev_spf_m8). make_figures_v2._apply_reruns substitutes these rows."""
    P = json.load(open(RUNS / "pick_v4.json"))["spf"]
    old = json.load(open(RUNS / "r_main_add.spec.json"))          # as run
    assert old["base"] == BASE and old["seed_by"] == "snr"
    g = []
    for h in old["grid"]:
        if "spf_eps" not in h:
            continue
        f = P[str(nearest(h["snr_db"]))]
        if (h["spf_eps"], h["spf_K"], h["spf_M"]) != (f["spf_eps"], f["spf_K"], f["spf_M"]):
            g.append({"snr_db": h["snr_db"], "trials": h["trials"], "spf_eps": f["spf_eps"], "spf_K": f["spf_K"],
                      "spf_M": f["spf_M"], "receivers": ["spf-track", "genie-spf-track"]})
    assert g, "no pick changed"
    dump("r_main_spf", {"trials": old["trials"], "procs": 18, "seed0": old["seed0"], "seed_by": "snr", "base": BASE, "grid": g})


def r_ss():
    """Re-run of the single-shot per-block pilot ('conv') on the m_main and r_nmse frames (same seeds,
    trials and pilot-block count), with its pilot-window refit kept inside the region that the window
    observes and the acquisition searches (Config.ss_box). The earlier refit let a component's delay
    reach N_cp and its Doppler shift leave the admissible range; its response then left the window and
    its gain became unconstrained (held-out check on the 950001 seeds). Conv draws its frame first after
    the main frame, so a conv-only run sees the same random stream; make_figures_v2._apply_reruns
    substitutes these rows and asserts the channels."""
    for name, src in (("r_ss_main", "m_main"), ("r_ss_nmse", "r_nmse")):
        old = json.load(open(RUNS / f"{src}.spec.json"))          # as run
        base = old["base"]
        g = []
        for h in old["grid"]:
            if "conv" not in h.get("receivers", base.get("receivers", [])):
                continue
            p = {"snr_db": h["snr_db"], "trials": h.get("trials", old["trials"]), "Bp": h.get("Bp", base.get("Bp", 1)),
                 "receivers": ["conv"], "ss_box": True}
            if h.get("nmse", base.get("nmse", False)):
                p["nmse"] = True
            g.append(p)
        assert g and all(p["Bp"] == 1 for p in g)
        dump(name, {"trials": old["trials"], "procs": 4, "seed0": old["seed0"], "seed_by": old["seed_by"], "base": base, "grid": g})


SPECS_ALL = {"r_chan": r_chan, "r_cg": r_cg, "r_lat": r_lat, "r_main_add": r_main_add, "r_nmse": r_nmse, "r_qam": r_qam,
             "r_main_spf": r_main_spf, "r_ss": r_ss}

if __name__ == "__main__":
    assert sys.argv[1:], "name the specs to build: the evaluation specs that have run must not be rebuilt"
    for n in sys.argv[1:]:
        try:
            SPECS_ALL[n]()
        except (FileNotFoundError, KeyError, TypeError) as e:
            print(f"{n}: inputs not ready ({e!r})")
