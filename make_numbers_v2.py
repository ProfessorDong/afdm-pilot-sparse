"""Numbers quoted in the manuscript and its supplement that make_numbers.py does not produce.

Writes paper/numbers_v2.tex (one \\newcommand per macro) and runs/numbers_v2.json (value and
provenance of every macro). Nothing in the prose is typed by hand. Sections:
  analytic   closed forms of Sections II-IV (design rules, physical mapping)
  results    sweep statistics of the new experiments (added as the sweeps complete)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "paper" / "numbers_v2.tex"
sys.path.insert(0, str(ROOT))

NUM = {}


def pct_ci(m, lo, hi, digits=1):
    """Signed percentage with its interval, typeset in math mode (true minus signs). A nonzero value that
    would print as +0.0 or -0.0 gets more digits (up to three), so that it is not mistaken for zero."""
    def f(v):
        for d in range(digits, digits + 3):
            s = ("{:+.%df}" % d).format(v)
            if v == 0 or float(s) != 0:
                return s
        return s
    return "$" + f(100 * m) + "\\%$\\,$[" + f(100 * lo) + "," + f(100 * hi) + "]$"


def put(name, value, source, fmt=None, rnd=None):
    s = value if isinstance(value, str) else (fmt.format(value if rnd is None else _round_dir(value, fmt, rnd)) if fmt else str(value))
    assert name not in NUM, name
    assert re.fullmatch(r"Num[A-Za-z]+", name), f"{name}: a LaTeX command name holds letters only"
    NUM[name] = {"tex": s, "source": source, "value": value if not isinstance(value, np.generic) else value.item()}


def _round_dir(value, fmt, rnd):
    """Round for print in the direction that keeps a bound statement true: "up" for "at most/within/up to",
    "down" for "at least". The decimals come from fmt; the stored value stays raw."""
    import math, re as _re
    d = int(_re.search(r"\.(\d+)f", fmt).group(1))
    s = 10 ** d
    return (math.ceil(value * s - 1e-9) if rnd == "up" else math.floor(value * s + 1e-9)) / s


def analytic():
    from mbafdm import MBAFDM
    from engine import Config, ofdm_comb_system
    S = MBAFDM()
    beta, N = S.beta, S.N
    vu = (N * N - 1) / (12 * N * N)
    put("NumGuardChirps", int(len(S.zero_set)), "MBAFDM().zero_set: reserved region |Z|")
    So = ofdm_comb_system(Config())
    put("NumCombReserved", int(len(So.zero_set)), "engine.ofdm_comb_system: (l_max+1)(4(alpha_max+xi)+1) tones")
    from channels import CDL
    put("NumCdlAsaMin", min(m["cASA"] for m in CDL.values()), "channels.CDL: smallest cluster ASA of CDL-A..E (deg)", "{:.0f}")
    put("NumCdlAsaMax", max(m["cASA"] for m in CDL.values()), "channels.CDL: largest cluster ASA of CDL-A..E (deg)", "{:.0f}")
    # pilot-energy rule: rho_CR(1) <= rho0 requires E >= P (3 + beta^2/v_u) / (2 rho0), P = 4, rho0 = 1/4
    P, rho0 = 4, 0.25
    put("NumEminPilot", P * (3 + beta ** 2 / vu) / (2 * rho0), "Cor. 2 rule, P=4, rho0=1/4", "{:.0f}")
    # coherence condition, eq. (coh): sigma_kappa <= sigma/(2 pi beta) sqrt(rho0/P_c);
    # sigma_theta = sigma_kappa / kappa_max at broadside; SNR 12 dB, P_c = 1/4, rho0 = 1/4, kappa_max = 3
    sigma = np.sqrt(10 ** (-12 / 10))
    sk = sigma / (2 * np.pi * beta) * np.sqrt(rho0 / 0.25)
    put("NumCohAngleDeg", float(np.degrees(sk / 3.0)), "Prop. coherence, 12 dB, Pc=1/4, rho0=1/4, kmax=3", "{:.2f}")
    put("NumCohSigmaKappa", float(sk), "Prop. coherence, sigma_kappa bound at 12 dB", "{:.3f}")
    # physical mapping (HSR): 5.9 GHz, 1 kHz subcarrier spacing, kappa_max = 3
    c, fc, df = 299792458.0, 5.9e9, 1e3
    v = 3 * df * c / fc                      # m/s giving a maximum Doppler of 3 subcarrier spacings
    Tb = (N + S.Ncp) / (N * df)
    frame = 16 * Tb
    put("NumTrainMoveM", v * frame, "HSR mapping: v * 16 blocks", "{:.1f}")
    Bl = max(json.load(open(RUNS / "m_frame.spec.json"))["grid"], key=lambda g: g.get("B", 0))["B"]
    put("NumFrameLongMs", 1e3 * Bl * Tb, f"HSR mapping: duration of the longest frame of m_frame (B = {Bl})", "{:.0f}")
    put("NumDelayDriftNs", v * frame / c * 1e9, "HSR mapping: largest delay change over a frame", "{:.1f}", rnd="up")
    put("NumSamplePeriodUs", 1e6 / (N * df), "HSR mapping: sample period 1/(N df)", "{:.2f}")
    # an equal-power pair 0.1 apart in Doppler as a two-ray cluster: |phi(beta)| = |cos(pi dk beta)|,
    # one-step error P_c (1 - |phi|^2) relative to the noise at 12 dB, P_c = 1 (the pair is the channel).
    # Sec. VI-H uses this (and NumJointPairTwoDb) to explain the throughput dip of m_two, so the dip must lie at 0.1
    dip = json.load(open(RUNS / "numbers.json"))["NumTwoMinDk"]["value"]
    assert dip == "0.1", f"m_two has its throughput dip at dk = {dip}; Sec. VI-H and these macros assume 0.1"
    rp = 10 ** 1.2 * np.sin(np.pi * 0.1 * beta) ** 2
    put("NumPairCohDb", 10 * np.log10(rp), "Prop. coherence for a two-ray pair, dk=0.1, 12 dB", "{:.1f}")
    # Sec. VI-H: a two-component fit is not bound by this floor. The joint benchmark of the same pair (checks.joint_rho:
    # two paths, equal delay, equal powers, L known blocks of energy N; relative to the noise, sigma^2-free), at the
    # same separation 0.1, for L = 2 blocks (the merge rule still merges the pair; one block at 12 dB lies outside the
    # local regime of the bound), averaged over 400 draws of the geometry, phases and data, like the floor
    from checks import joint_rho, make_system
    from engine import Config
    Sj, rng = make_system(Config()), np.random.default_rng(61)
    rj = []
    for _ in range(400):
        l0 = int(rng.integers(0, Sj.ell_max + 1)); k0 = rng.uniform(-Sj.alpha_max, Sj.alpha_max - 0.1)
        hp = np.array([1, np.exp(1j * rng.uniform(0, 2 * np.pi))]) / np.sqrt(2)
        rj += joint_rho(Sj, [(l0, k0), (l0, k0 + 0.1)], hp, 2, 2, rng, draws=1)[0]
    jm = 10 * np.log10(np.mean(rj))
    assert jm < 10 * np.log10(rp) - 10 and 10 * np.log10(np.percentile(rj, 90)) < 10 * np.log10(rp), "joint benchmark not far below the floor: revise VI-H"
    put("NumJointPairTwoDb", jm, "checks.joint_rho: mean rho_J (relative to the noise), equal-power pair, equal delay, dk=0.1, L=2, 400 draws", "\\ensuremath{{{:.0f}}}")


def _pairs(name, a_key, b_key, where):
    """Paired whole-frame bootstrap of mean(a)/mean(b) - 1 over the frames that ran both
    configurations (same seed); where(cfg) selects the grid points; a_key/b_key map a grid
    point to the configuration label."""
    spec = json.load(open(RUNS / f"{name}.spec.json"))
    rows = [json.loads(l) for l in open(RUNS / f"{name}.jsonl")]
    by = {}
    for r in rows:
        if not r.get("ok"):
            continue
        g = {**spec.get("base", {}), **spec["grid"][r["point"]]}
        if not where(g):
            continue
        by.setdefault(r["seed"], {})[g["excl"]] = sum(r["track"]["goodbits"])
    pr = [(v[a_key], v[b_key]) for v in by.values() if a_key in v and b_key in v]
    x, y = np.array(pr, float).T
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (4000, len(x)))
    rel = x[idx].mean(1) / y[idx].mean(1) - 1
    return x.mean() / y.mean() - 1, np.percentile(rel, 2.5), np.percentile(rel, 97.5), len(x)


def results_tuning():
    """Tuning facts quoted in the supplement: the pilot-window size that limits M, and the
    iteration check of the published estimator (held-out channels, 12 dB, eps 0.5, M 4)."""
    from mbafdm import MBAFDM
    from make_figures_v2 import complete
    S = MBAFDM()
    put("NumPilotWindow", len(S.W), "MBAFDM().W: chirps of the pilot response window")
    put("NumSpMaxM", max(m for m in (1, 2, 4, 8, 16) if S.N % m == 0 and S.N // m >= len(S.W)),
        "largest M with disjoint windows (N/M >= |W|, M | N)")
    P = json.load(open(RUNS / "pick_v4.json"))
    chk = {int(k): v for k, v in P["zheng"]["iteration_check_12dB_eps0.5_M4"].items()}
    if complete("dev_zheng_post_iter"):      # iteration check of the re-tuned variant: every count on the same frames
        sp_it = json.load(open(RUNS / "dev_zheng_post_iter.spec.json"))
        by_it = {}
        for r in map(json.loads, open(RUNS / "dev_zheng_post_iter.jsonl")):
            if r.get("ok"):
                by_it.setdefault(sp_it["grid"][r["point"]]["zh_iters"], {})[r["seed"]] = _tpf(r, "zheng")
        it, top = P["zheng"]["zh_iters"], max(by_it)
        assert len({frozenset(v) for v in by_it.values()}) == 1, "every iteration count runs the same frames"
        assert all(abs(np.mean(list(by_it[k].values())) - chk[k]) < 1e-12 for k in by_it), "pick_v4 iteration check"
        put("NumZhFortyChanged", sum(by_it[top][x] != by_it[it][x] for x in by_it[it]),
            f"held-out frames whose zheng throughput differs between {top} and {it} iterations, 12 dB")
        put("NumZhCheckFrames", len(by_it[it]), "held-out frames of the iteration check")
        put("NumZhItMax", top, "dev_zheng_post_iter: largest iteration count of the check", "{:d}")
        put("NumZhItTpChosen", chk[it], f"held-out zheng throughput, {it} (chosen) iterations, 12 dB", "{:.3f}")
    ks = [x for x in (4, 8, 12, 16, 20) if P["zheng"][str(x)]["zh_k"] != 3.0]
    put("NumZhKChangedSnrs", " and ".join([", ".join(str(x) for x in ks[:-1]), str(ks[-1])]) if len(ks) > 1 else
        (str(ks[0]) if ks else "none"), "pick_v4 zheng: tuning SNRs where k = 3 was not kept")
    put("NumZhKNew", "{:g}".format(P["zheng"][str(ks[0])]["zh_k"]) if ks and len({P["zheng"][str(x)]["zh_k"] for x in ks}) == 1
        else "?", "pick_v4 zheng: the threshold coefficient chosen where 3 was not kept (one value expected)")
    tr = set()                                # frames per configuration of every tuning sweep (trials 0: unused points)
    import pick_v4
    for n in ("tune_v2", "tune_v3", "tune_v4", "tune_v5", "tune_v6", "dev_spf", "dev_spf_ext", "dev_qam_sp",
              "dev_qam_sp_ext", "dev_qam_m", "dev_spf_m", "dev_spf_m8", "dev_qam_m2", "dev_zheng_post_iter",
              "dev_zheng_post_k", *pick_v4.zh_tune_sweeps()):
        if (RUNS / f"{n}.spec.json").exists():
            s = json.load(open(RUNS / f"{n}.spec.json"))
            tr |= {g.get("trials", s.get("trials")) for g in s["grid"]} - {0}
    put("NumTuneFramesMin", min(tr), "min frames per configuration over the tuning sweeps")
    put("NumTuneFramesMax", max(tr), "max frames per configuration over the tuning sweeps")
    put("NumZhIters", P["zheng"]["zh_iters"], "pick_v4: iterations of the published estimator")
    lat = [P["spf"][str(x)]["spf_K"] - 1 for x in (8, 12, 16, 20)]      # buffered blocks of the tuned first-block pilot
    put("NumSpfLatMin", min(lat), "pick_v4 spf: K - 1, min over 8-20 dB")
    put("NumSpfLatMax", max(lat), "pick_v4 spf: K - 1, max over 8-20 dB")
    T5 = json.load(open(RUNS / "tune_v5_choice.json"))["choice"]["sp_track"]
    assert all(T5[str(x)]["K_or_iters"] == 16 for x in (4, 8, 12, 16, 20)), "text says: the whole frame"
    # the per-block superimposed pilot chose the largest iteration count of its grid (20) at 8 dB: its gain from
    # 16 to 20 iterations at the chosen eps and M (paired, held-out) shows that the iterations have converged
    import pick_v3
    d3 = {}
    for nm in ("tune_v2", "tune_v3", "tune_v4", "tune_v5", "tune_v6"):
        if (RUNS / f"{nm}.jsonl").exists():
            for k, v in pick_v3.rows_by_config(nm).items():
                d3.setdefault(k, {}).update(v)
    c8 = json.load(open(RUNS / "tune_v5_choice.json"))["choice"]["sp"]["8"]
    assert c8["K_or_iters"] == max(k[3] for k in d3 if k[:3] == ("sp", 8, c8["M"])), "text: the largest iteration count"
    a, b = d3[("sp", 8, c8["M"], c8["K_or_iters"], c8["eps"])], d3[("sp", 8, c8["M"], 16, c8["eps"])]
    s = sorted(set(a) & set(b))
    put("NumSpItGainPct", f"${100 * (np.mean([a[k] for k in s]) / np.mean([b[k] for k in s]) - 1):+.1f}\\%$",
        f"tune_v2-v6 sp at 8 dB: {c8['K_or_iters']} vs 16 iterations, eps {c8['eps']}, M {c8['M']}, {len(s)} paired frames")
    put("NumSpItMax", c8["K_or_iters"], "pick_v3 sp at 8 dB: chosen (largest) iteration count")
    # Supplement S-X, typed there as results until 2026-12-05: where a choice lay on an edge of its grid
    ch = json.load(open(RUNS / "tune_v5_choice.json"))["choice"]
    itmax = max(k[3] for k in d3 if k[0] == "sp")
    edge = sorted(int(x) for x, v in ch["sp"].items() if v["K_or_iters"] == itmax)
    assert edge == [8], f"S-X describes only 8 dB, where NumSpItGainPct is measured: {edge}"
    put("NumSpItEdgeSnr", f"{edge[0]}", f"tune_v5_choice sp: tuning SNRs whose choice is the largest iteration count ({itmax})")
    P4c = json.load(open(RUNS / "pick_v4.json"))
    full = 16 * max(max(r["track"]["goodbits"]) for r in _by_snr("m_main", bp=1)[20].values()) / (16 * 520)
    picks = [(int(x), v["tp"]) for g in ("sp_track", "sp_track_ll", "sp") for x, v in ch[g].items()]
    picks += [(int(x), v["tp"]) for g in ("spf", "zheng") for x, v in P4c[g].items() if x.isdigit()]
    ceil = sorted({x for x, t in picks if abs(t - full) < 1e-9})
    assert ceil and ceil == [x for x in sorted({x for x, _ in picks}) if x >= ceil[0]], ("ceiling reached at", ceil)
    put("NumTuneCeilFrom", f"{ceil[0]}", f"tuning SNRs at which a QPSK choice decodes every block of its held-out frames ({full:.4f} bit/s/Hz): {ceil}")
    ext = sorted({g["snr_db"] for g in json.load(open(RUNS / "dev_qam_sp_ext.spec.json"))["grid"]})
    put("NumQamSpExtSnrs", " and ".join(str(x) for x in ext) if len(ext) == 2 else ", ".join(map(str, ext[:-1])) + " and " + str(ext[-1]),
        "dev_qam_sp_ext: SNRs at which the 16-QAM grid of the pilot in every block was extended")
    words = {0: "Zero", 3: "Three", 12: "Twelve", 20: "Twenty", 40: "Forty"}
    for k, w in words.items():
        if k in chk:
            put(f"NumZhItTp{w}", chk[k], f"held-out zheng throughput, {k} iterations, 12 dB", "{:.3f}")
    if 40 in chk:
        it = P["zheng"]["zh_iters"]
        put("NumZhFortyGainPct", f"${100 * (chk[40] / chk[it] - 1):+.1f}\\%$", f"held-out: 40 vs {it} (chosen) iterations, 12 dB")


def results_robust():
    """Paired intervals for the m_robust comparisons the operating-limits text makes (10 dB, all points of
    an SNR on the same frames): path births and Doppler drift, proposed receiver against periodic and
    per-block pilots, and the window variant (re-acquisition after every block) against the default."""
    spec = json.load(open(RUNS / "m_robust.spec.json"))
    S = {}
    for l in open(RUNS / "m_robust.jsonl"):
        r = json.loads(l)
        if r.get("ok"):
            S.setdefault(r["point"], {})[r["seed"]] = r
    def pts(**kw):
        return [i for i, g in enumerate(spec["grid"]) if all({**spec["base"], **g}.get(k) == v for k, v in kw.items())]
    def plain(i):
        return "window" not in spec["grid"][i] and not spec["grid"][i].get("model_rho")
    for bf, tag in ((0.25, "Q"), (0.5, "H")):
        i0 = [i for i in pts(born_frac=bf) if plain(i)][0]
        iw = [i for i in pts(born_frac=bf) if "window" in spec["grid"][i]][0]
        s = sorted(S[i0]); assert s == sorted(S[iw])
        tr = [_tpf(S[i0][k], "track") for k in s]
        for rx, nm in (("ptrack4", "Ptrack"), ("conv-da", "Conv")):
            m, lo, hi, n = _rel(tr, [_tpf(S[i0][k], rx) for k in s])
            put(f"NumBorn{tag}Over{nm}Ci", pct_ci(m, lo, hi), f"m_robust born {bf}: track vs {rx}, {n} paired frames")
        m, lo, hi, n = _rel([_tpf(S[iw][k], "track") for k in s], tr)
        put(f"NumBorn{tag}WinGainCi", pct_ci(m, lo, hi), f"m_robust born {bf}: window 8 + re-acquisition every block vs track")
    for rm, tag in ((0.01, "Ten"), (0.02, "Twenty")):
        i0 = [i for i in pts(rho_max=rm) if plain(i)][0]
        s = sorted(S[i0])
        m, lo, hi, n = _rel([_tpf(S[i0][k], "track") for k in s], [_tpf(S[i0][k], "ptrack4") for k in s])
        put(f"NumDrift{tag}OverPtrackCi", pct_ci(m, lo, hi), f"m_robust drift {rm}: track vs ptrack4, {n} paired frames")
    # shares of perfect CSI (as in Fig. nonstat): largest phase noise and the fastest drift
    mean = lambda i, rx: np.mean([_tpf(r, rx) for r in S[i].values()])
    ipn = max((i for i, g in enumerate(spec["grid"]) if g.get("pn_var")), key=lambda i: spec["grid"][i]["pn_var"])
    for rx, nm in (("track", "Track"), ("genie-det", "GenieDet"), ("conv-da", "Conv")):
        put(f"NumPnHi{nm}Pct", 100 * mean(ipn, rx) / mean(ipn, "genie"), f"m_robust largest phase noise: {rx} / genie", "{:.0f}\\%")
    idr = [i for i in pts(rho_max=0.02)]
    i0 = [i for i in idr if plain(i)][0]
    g0 = mean(i0, "genie")
    put("NumDriftHiTrackPct", 100 * mean(i0, "track") / g0, "m_robust drift 0.02: track / genie", "{:.0f}\\%")
    put("NumDriftHiWinPct", 100 * mean([i for i in idr if "window" in spec["grid"][i]][0], "track") / g0,
        "m_robust drift 0.02: window 6 / genie (same frames)", "{:.0f}\\%")
    put("NumDriftHiRatePct", 100 * mean([i for i in idr if spec["grid"][i].get("model_rho")][0], "track") / g0,
        "m_robust drift 0.02: Doppler-rate model / genie (same frames)", "{:.0f}\\%")
    # text claim: periodic pilot blocks are in no condition clearly better than BOTH alternatives
    for i, g in enumerate(spec["grid"]):
        if "ptrack4" in g.get("receivers", []):
            s = sorted(S[i]); pt = [_tpf(S[i][k], "ptrack4") for k in s]
            lo_t = _rel(pt, [_tpf(S[i][k], "track") for k in s])[1]
            lo_c = _rel(pt, [_tpf(S[i][k], "conv-da") for k in s])[1]
            assert not (lo_t > 0 and lo_c > 0), f"text says periodic pilots are never clearly best: m_robust point {i}"


def _and_list(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def results_mcheck():
    """Held-out pilot-chirp checks (pick_v4): the first-block superimposed pilot was tuned with one chirp; at its
    chosen (eps, K), dev_spf_m (QPSK) and dev_qam_m (16-QAM) add M = 2, 4 on the same seeds. Reported: the
    paired change of the held-out throughput relative to M = 1, over all checked points (fixed before the
    data were seen); and the 16-QAM choices of M for the superimposed pilot in every block. Where more chirps
    won, eps and K were re-optimized with them (dev_spf_m8, dev_qam_m2): the text says their choice did not change."""
    from make_figures_v2 import complete
    for base, ext, tag in (("dev_spf", "dev_spf_m", "Spf"), ("dev_qam_sp", "dev_qam_m", "QamSpf")):
        if not (complete(ext) and complete(base)):
            continue
        S1, S2 = (json.load(open(RUNS / f"{n}.spec.json")) for n in (base, ext))
        R1, R2 = _seed_rows(base), _seed_rows(ext)
        rel = []
        for i, g in enumerate(S2["grid"]):
            if "spf_eps" not in g:
                continue
            (rx,) = g["receivers"]
            (j,) = [k for k, h in enumerate(S1["grid"]) if h["snr_db"] == g["snr_db"] and h.get("spf_eps") == g["spf_eps"]
                    and h.get("spf_M", 1) == 1 and rx in h["receivers"]]
            assert set(R1[j]) == set(R2[i]), "the check reuses the seeds of the tuning sweep"
            for s in R2[i]:
                assert all(np.allclose(R1[j][s]["true"][k], R2[i][s]["true"][k]) for k in ("tau", "kappa", "h_abs"))
            m, lo, hh, n = _rel([_tpf(R2[i][s], rx) for s in R2[i]], [_tpf(R1[j][s], rx) for s in R2[i]])
            rel.append((m, lo, hh, g["snr_db"], g["spf_M"]))
        # the supplement says that more chirps were never ahead with a 95% interval above zero
        assert not any(x[1] > 0 for x in rel), f"{ext}: a chirp count is significantly better; revise the text"
        P4 = json.load(open(RUNS / "pick_v4.json"))
        pk = P4["spf"] if tag == "Spf" else {s: {"spf_M": v["M"], "spf_eps": v["eps"], "spf_K": v["K"]} for s, v in P4["qam"]["first"].items()}
        won = [x for x in rel if pk[str(x[3])]["spf_M"] == x[4] and x[4] > 1]
        if tag == "QamSpf":      # 16-QAM: the text names the SNRs where more chirps had the highest mean in this
            best = {}            # check (ties to fewer chirps, as in pick_v4), and the one chirp count
            for m, lo, hh, s, M in sorted(rel, key=lambda x: x[4]):
                if m > best.get(s, (0.0, 1))[0] * (1 + 1e-12) + 1e-12:
                    best[s] = (m, M)
            wins = {s: M for s, (m, M) in best.items() if M > 1}
            # the supplement: the one-chirp search chose pilot-only blocks (eps = 1) at every SNR (the M check runs at
            # those choices), and the final choice is a single pilot-only block (K_f = 1, eps = 1) at every SNR
            assert {g["spf_eps"] for g in S2["grid"] if "spf_eps" in g} == {1.0}, "one-chirp 16-QAM first-block choice"
            assert all(v["eps"] == 1.0 and v["K"] == 1 for v in P4["qam"]["first"].values()), "final 16-QAM first-block choice"
            if wins:
                (Mw,) = set(wins.values())
                put("NumQamSpfMWinSnrs", _and_list(sorted(wins)), f"{ext}: SNRs where M = {Mw} had the highest mean at the M = 1 choice")
                put("NumQamSpfMWinM", Mw, f"{ext}: that M", "{:d}")
            won = []
        assert len(won) <= 1, "the text names one SNR"
        if won:
            m, lo, hh, s, M = won[0]
            put(f"Num{tag}MWinSnr", s, f"{ext}: SNR whose pick moved to M = {M}", "{:d}")
            put(f"Num{tag}MWinM", M, f"{ext}: the chosen M there", "{:d}")
            put(f"Num{tag}MWinCi", pct_ci(m, lo, hh), f"{ext}: M = {M} vs M = 1 at the chosen (eps, K), {s} dB, paired")
        put(f"Num{tag}MChangeMin", f"${100 * min(x[0] for x in rel):+.1f}\\%$", f"{ext}: M = 2, 4 vs M = 1, min over {len(rel)} points")
        put(f"Num{tag}MChangeMax", f"${100 * max(x[0] for x in rel):+.1f}\\%$", f"{ext}: M = 2, 4 vs M = 1, max over {len(rel)} points")
        put(f"Num{tag}MSigCount", sum(1 for x in rel if x[1] > 0), f"{ext}: points where M > 1 is ahead with a 95% interval above zero", "{:d}")
        put(f"Num{tag}MPoints", len(rel), f"{ext}: checked points", "{:d}")
        sn = sorted({x[3] for x in rel})
        put(f"Num{tag}MSnrs", _and_list(sn), f"{ext}: SNRs of the checks")
        if tag == "Spf":     # the other tuning SNRs: the pick reaches the largest possible throughput with M = 1
            rest = sorted(int(s) for s in pk if int(s) not in sn)
            ceil = 16 * 490 / (16 * 520)
            assert all(abs(P4["spf"][str(s)]["tp"] - ceil) < 1e-9 and pk[str(s)]["spf_M"] == 1 for s in rest), "ceiling"
            put("NumSpfCeilSnrs", " and ".join(map(str, rest)), "pick_v4 spf: tuning SNRs at the throughput ceiling with M = 1")
    P = json.load(open(RUNS / "pick_v4.json"))
    if complete("dev_spf_m8"):
        S8 = json.load(open(RUNS / "dev_spf_m8.spec.json"))
        (s8,) = {g["snr_db"] for g in S8["grid"]}
        c = P["spf"][str(s8)]
        R0 = _seed_rows("dev_spf"); S0 = json.load(open(RUNS / "dev_spf.spec.json"))
        S0e = json.load(open(RUNS / "dev_spf_ext.spec.json")); R0e = _seed_rows("dev_spf_ext")
        def best_at_M1():
            acc = {}
            for S, R in ((S0, R0), (S0e, R0e)):
                for i, g in enumerate(S["grid"]):
                    if g["snr_db"] == s8:
                        for rx in g["receivers"]:
                            acc[(g["spf_eps"], int(rx[9:]))] = np.mean([_tpf(r, rx) for r in R[i].values()])
            top = max(acc.values())                 # pick_v4 rule: 0.1% band, then more K, then a larger eps
            return sorted([k for k, v in acc.items() if v >= top * (1 - 1e-3)], key=lambda k: (-k[1], -k[0]))[0]
        # the supplement says that re-tuning eps and K with the new chirp count left them unchanged
        assert (c["spf_eps"], c["spf_K"]) == best_at_M1() and c["spf_M"] == S8["grid"][0]["spf_M"], "revise the text"
        put("NumSpfCoordFrames", S8["trials"], "dev_spf_m8: held-out frames per configuration", "{:d}")
    if complete("dev_qam_m") and P.get("qam"):
        q = P["qam"]["all"]
        put("NumQamSptMList", ", ".join(str(q[k]["M"]) for k in sorted(q, key=int)), "pick_v4 qam: chosen M per tuning SNR, sp-track")
        put("NumQamTuneSnrs", ", ".join(sorted(q, key=int)[:-1]) + " and " + sorted(q, key=int)[-1], "pick_v4 qam: tuning SNRs")
        # the supplement says: (i) one acquisition block never beat four (so M was varied for K_a = 4 and 16 only),
        # (ii) the first-block pilot chose a pilot-only block (eps = 1) at every tuning SNR
        acc = {}
        for n in ("dev_qam_sp", "dev_qam_sp_ext"):
            S_ = json.load(open(RUNS / f"{n}.spec.json"))
            for i, rows in _seed_rows(n).items():
                g = S_["grid"][i]
                for rx in g["receivers"]:
                    if rx.startswith("sp-track"):
                        acc[(g["snr_db"], g["spt_eps"], int(rx[8:]))] = np.mean([_tpf(r, rx) for r in rows.values()])
        assert all(v <= acc[(sn, e, 4)] for (sn, e, k), v in acc.items() if k == 1), "K_a = 1 beat K_a = 4: revise the text"
        assert all(v["eps"] == 1.0 for v in P["qam"]["first"].values()), "a 16-QAM first-block pick is not pilot-only: revise the text"
        # Sec. VI-E: "a pilot-only first block, with K_f = 1 and eps = 1, and thus without latency"
        assert all(v["K"] == 1 for v in P["qam"]["first"].values()), "a 16-QAM first-block pick has K_f > 1: revise Sec. VI-E"
    if complete("dev_qam_m2") and complete("dev_qam_m3") and P.get("qam"):
        # the supplement says: where more chirps won (dev_qam_m), the pilot fraction, the number of blocks and the
        # number of chirps were tuned in turn on the same frames until none changed (dev_qam_m2: eps and K with
        # M = 2; dev_qam_m3: M = 4 at the new 10 dB choice). Check that the coordinate search has converged: at
        # each such SNR the pick is the rule's choice over the full (eps, K) grid at its M, and over M = 1, 2, 4 at
        # its (eps, K).
        acc = {}
        for n in ("dev_qam_sp", "dev_qam_m", "dev_qam_m2", "dev_qam_m3"):
            S_ = json.load(open(RUNS / f"{n}.spec.json"))
            for i, rows in _seed_rows(n).items():
                g = S_["grid"][i]
                if "spf_eps" in g:
                    for rx in g["receivers"]:
                        k = (g["snr_db"], g["spf_eps"], int(rx[9:]), g.get("spf_M", 1))
                        assert k not in acc, f"{k} appears twice"
                        acc[k] = np.mean([_tpf(r, rx) for r in rows.values()])
        moved = {int(s) for s, v in P["qam"]["first"].items() if v["M"] > 1}
        m2 = {g["snr_db"] for g in json.load(open(RUNS / "dev_qam_m2.spec.json"))["grid"]}
        assert moved <= m2, "the coordinate step covers every SNR where M moved"
        def rule(keys):       # pick_v4.pick_qam: 0.1% band, then more K, fewer M, larger eps
            top = max(acc[k] for k in keys)
            return sorted([k for k in keys if acc[k] >= top * (1 - 1e-3)], key=lambda k: (-k[2], k[3], -k[1]))[0]
        grid_eK = {(k[1], k[2]) for k in acc if k[0] in m2 and k[3] == 1}
        for s in sorted(m2):
            c = P["qam"]["first"][str(s)]
            e, K, Mc = c["eps"], c["K"], c["M"]
            slice_eK = [(s, a, b, Mc) for a, b in grid_eK]
            assert all(k in acc for k in slice_eK), f"{s} dB: the (eps, K) grid at M = {Mc} is incomplete"
            slice_M = [(s, e, K, m) for m in (1, 2, 4)]
            assert all(k in acc for k in slice_M), f"{s} dB: M = 1, 2, 4 not all run at ({e}, {K})"
            assert rule(slice_eK) == (s, e, K, Mc) and rule(slice_M) == (s, e, K, Mc), f"{s} dB: coordinate search not converged"
        Sm = json.load(open(RUNS / "dev_qam_m2.spec.json"))
        put("NumQamSpfCoordFrames", Sm["trials"], "dev_qam_m2/m3: held-out frames per configuration", "{:d}")


def results_diag_grid():
    """Held-out diagnostic (diag_grid.py): the estimator of Zheng et al. at 20 dB on its own channel model
    (integer delays and Doppler shifts) and on the reference fractional channel, same seeds: throughput as a
    share of data blocks decoded and channel NMSE (the throughput share of perfect CSI was pre-specified, but the
    perfect-CSI reference of these specs is the pilot-sparse frame, so the block share is reported instead)."""
    from make_figures_v2 import complete
    seen = []
    for name, tag in (("diag_zheng_int_post", "Int"), ("diag_zheng_frac_post", "Frac")):
        if not complete(name):
            continue
        rows = [r for r in map(json.loads, open(RUNS / f"{name}.jsonl")) if r.get("ok")]
        spec = json.load(open(RUNS / f"{name}.spec.json"))
        (g,) = [{**spec["base"], **x} for x in spec["grid"]]
        zp = json.load(open(RUNS / "pick_v4.json"))["zheng"]
        pk = zp[str(g["snr_db"])]
        assert (g["zh_eps"], g["zh_M"], g["zh_iters"], g.get("zh_k", 3.0), g["zh_noise"]) == \
            (pk["zh_eps"], pk["zh_M"], zp["zh_iters"], pk["zh_k"], zp["zh_noise"]), \
            "the diagnostic runs the evaluation configuration of its SNR"
        seen.append((g["snr_db"], sorted(r["seed"] for r in rows)))
        if tag == "Int":     # the patch must show in the recorded channels
            assert all(float(k).is_integer() and float(d).is_integer() for r in rows
                       for k, d in zip(r["true"]["kappa"], r["true"]["tau"])), "integer grid expected"
        # share of data blocks that pass the CRC (the perfect-CSI reference "genie" is the pilot-sparse frame,
        # which carries less payload than the superimposed frame, so a throughput ratio would mix two frames)
        nb = [len(r["zheng"]["goodbits"]) for r in rows]
        assert set(nb) == {16}, "every block of the superimposed frame carries data"
        ok = np.mean([b > 0 for r in rows for b in r["zheng"]["goodbits"]])
        put(f"NumZh{tag}BlockPct", 100 * ok, f"{name}: zheng, share of the {sum(nb)} data blocks decoded, {g['snr_db']} dB", "{:.0f}\\%")
        v = [x for r in rows for x in r.get("nmse-zheng", []) if x is not None]
        put(f"NumZh{tag}NmseDb", 10 * np.log10(np.mean(v)), f"{name}: zheng mean channel NMSE (dB), {g['snr_db']} dB", "\\ensuremath{{{:.1f}}}")
    if len(seen) == 2:
        assert seen[0] == seen[1], "integer and fractional runs share the SNR and the seeds"
    if seen:
        put("NumZhDiagSnr", seen[0][0], "diag_zheng_int_post/frac_post: SNR (dB)", "{:d}")
        put("NumZhDiagFrames", len(seen[0][1]), "diag_zheng_int_post/frac_post: frames per channel model")


def results_qam_diag():
    """Held-out diagnostic (diag_qam_sp, 16-QAM development channels; added after r_qam was seen): perfect CSI on
    the superimposed frame (genie-sp) against the superimposed pilot + tracker, at the configurations that r_qam
    evaluates. Sec. VI-E: where that frame with perfect CSI carries at least as much as the pilot-sparse frame,
    the tracker keeps NumQamSpKeepMin to NumQamSpKeepMax of it; with QPSK (evaluation channels, m_main sp-track
    against r_main_add genie-sp, paired), at least NumSpKeepQpskMin from NumSpKeepQpskFrom dB upward."""
    from make_figures_v2 import complete, ready
    if not (complete("diag_qam_sp") and complete("r_qam") and ready("r_main_add")):
        return
    spec = json.load(open(RUNS / "diag_qam_sp.spec.json"))
    evg = {g["snr_db"]: g for g in json.load(open(RUNS / "r_qam.spec.json"))["grid"]}
    rows = [r for r in map(json.loads, open(RUNS / "diag_qam_sp.jsonl")) if r.get("ok")]
    assert spec["seed0"] != json.load(open(RUNS / "r_qam.spec.json"))["seed0"], "held-out channels"
    keep, nfr = {}, set()
    for i, g in enumerate(spec["grid"]):
        e = evg[g["snr_db"]]
        assert (g["spt_eps"], g["spt_M"], g["sp_acq_blocks"]) == (e["spt_eps"], e["spt_M"], e["sp_acq_blocks"]), \
            "the diagnostic runs the r_qam configuration of its SNR"
        R = [r for r in rows if r["point"] == i]
        nfr.add(len(R))
        t = {rx: np.mean([_tpf(r, rx) for r in R]) for rx in ("genie", "genie-sp", "sp-track")}
        if t["genie-sp"] >= t["genie"]:
            keep[g["snr_db"]] = 100 * t["sp-track"] / t["genie-sp"]
    assert sorted(keep) == [20, 24], f"Sec. VI-E names 20 and 24 dB: {sorted(keep)}"
    (n,) = nfr
    put("NumQamSpDiagFrames", n, "diag_qam_sp: frames per SNR", "{:d}")
    put("NumQamSpKeepMin", min(keep.values()), f"diag_qam_sp: sp-track / genie-sp, min over {sorted(keep)} dB", "{:.0f}\\%")
    put("NumQamSpKeepMax", max(keep.values()), f"diag_qam_sp: sp-track / genie-sp, max over {sorted(keep)} dB", "{:.0f}\\%")
    # QPSK: the same ratio on the evaluation channels (same pilot fraction and chirps in both sweeps)
    mg = {(g["snr_db"], g.get("Bp")): g for g in json.load(open(RUNS / "m_main.spec.json"))["grid"]}
    for g in json.load(open(RUNS / "r_main_add.spec.json"))["grid"]:
        if "genie-sp" in g.get("receivers", []):
            m = mg[(g["snr_db"], 1)]
            assert (m["spt_eps"], m.get("spt_M") or 1) == (g["spt_eps"], g.get("spt_M") or 1), "genie-sp frame = sp-track frame"
    A, M = _by_snr("r_main_add"), _by_snr("m_main", bp=1)
    rat = {}
    for s in A:
        xs = [(_tpf(M[s][k], "sp-track"), _tpf(r, "genie-sp")) for k, r in A[s].items() if "genie-sp" in r and "sp-track" in M[s].get(k, {})]
        if xs:
            a, b = np.array(xs).T
            rat[s] = 100 * a.mean() / b.mean()
    # channel NMSE on the same held-out channels (diag_qam_nmse: same seeds and configurations): median over blocks
    if complete("diag_qam_nmse"):
        sn = json.load(open(RUNS / "diag_qam_nmse.spec.json"))
        assert sn["seed0"] == spec["seed0"], "same held-out channels as diag_qam_sp"
        rn = [r for r in map(json.loads, open(RUNS / "diag_qam_nmse.jsonl")) if r.get("ok")]
        gap = {}
        for i, g in enumerate(sn["grid"]):
            e = evg[g["snr_db"]]
            assert (g["spt_eps"], g["spt_M"], g["sp_acq_blocks"]) == (e["spt_eps"], e["spt_M"], e["sp_acq_blocks"])
            R = [r for r in rn if r["point"] == i]
            med = {rx: 10 * np.log10(np.median([x for r in R for x in r["nmse-" + rx] if x is not None])) for rx in ("track", "sp-track")}
            gap[g["snr_db"]] = med["sp-track"] - med["track"]
        assert sorted(gap) == sorted(keep) and all(v > 0 for v in gap.values()), gap
        put("NumQamSpNmseGapMin", min(gap.values()), f"diag_qam_nmse: median NMSE sp-track minus track (dB), min over {sorted(gap)}", "{:.1f}")
        put("NumQamSpNmseGapMax", max(gap.values()), f"diag_qam_nmse: median NMSE sp-track minus track (dB), max over {sorted(gap)}", "{:.1f}")
    s0 = 12
    put("NumSpKeepQpskFrom", s0, "QPSK sp-track / genie-sp: lower end of the SNR range", "{:d}")
    put("NumSpKeepQpskMin", min(v for s, v in rat.items() if s >= s0), f"QPSK sp-track (m_main) / genie-sp (r_main_add), paired, min from {s0} dB",
        "{:.0f}\\%", rnd="down")


def results_zheng_var():
    """Held-out check (dev_zheng_var): which noise variance the LMMSE weights of Zheng et al. use after the first
    iteration. Their eq. (29) keeps the effective-noise variance of their Lemma 2 (data counted as noise, zh_noise
    "lemma2"); the check compares it with the noise variance alone ("post"), as their threshold (21) assumes
    after the first iteration, at the (eps, M, iterations) of each SNR before the re-tuning
    (runs/superseded/pick_v4_before_zheng_post.json). Paired by seed at each SNR."""
    from make_figures_v2 import complete
    if not complete("dev_zheng_var"):
        return
    spec = json.load(open(RUNS / "dev_zheng_var.spec.json"))
    held = {json.load(open(RUNS / f"{n}.spec.json"))["seed0"] for n in ("m_main", "r_main_add", "r_nmse")}
    assert spec["seed0"] not in held, "held-out seeds"
    P = json.load(open(RUNS / "superseded" / "pick_v4_before_zheng_post.json"))["zheng"]   # configurations it tested
    by = {}
    for r in map(json.loads, open(RUNS / "dev_zheng_var.jsonl")):
        if r.get("ok"):
            g = spec["grid"][r["point"]]
            assert (g["zh_eps"], g["zh_M"], g["zh_iters"]) == (P[str(g["snr_db"])]["zh_eps"], P[str(g["snr_db"])]["zh_M"], P["zh_iters"]), \
                "the check ran the configuration evaluated before the re-tuning"
            by.setdefault((g["snr_db"], g["zh_noise"], g["zh_prior"]), {})[r["seed"]] = _tpf(r, "zheng")
    words = {8: "Eight", 12: "Twelve", 16: "Sixteen", 20: "Twenty"}
    ns = set()
    for s in sorted({k[0] for k in by}):
        a, b = by[(s, "post", "lmmse")], by[(s, "lemma2", "lmmse")]
        seeds = sorted(set(a) & set(b))
        m, lo, hi, n = _rel([a[k] for k in seeds], [b[k] for k in seeds])
        ns.add(n)
        put(f"NumZhPost{words[s]}Ci", pct_ci(m, lo, hi), f"dev_zheng_var: zheng, noise-only LMMSE weights after the first iteration vs Lemma 2, {s} dB, paired over {n} held-out frames")
    assert len(ns) == 1, ns
    put("NumZhVarFrames", ns.pop(), "dev_zheng_var: held-out frames per SNR", "{:d}")


def results_ptrack_sched():
    """Held-out check (diag_ptrack_sched): with periodic pilots (K = 4) the
    tracker's scheduled re-acquisitions fall on pilot blocks and are skipped; counting data blocks instead
    (Config.reacq_sched_data) changes the throughput of periodic pilots by at most NumPtSchedMaxPct
    (supplement, implementation notes). Paired by seed within each condition."""
    from make_figures_v2 import complete
    if not complete("diag_ptrack_sched"):
        return
    spec = json.load(open(RUNS / "diag_ptrack_sched.spec.json"))
    assert spec["seed0"] not in {json.load(open(RUNS / f"{n}.spec.json"))["seed0"] for n in ("m_main", "m_robust", "r_chan")}, "held-out"
    by = {}
    for r in map(json.loads, open(RUNS / "diag_ptrack_sched.jsonl")):
        if r.get("ok"):
            g = {**spec["base"], **spec["grid"][r["point"]]}
            by.setdefault((g["snr_db"], g.get("born_frac", 0.0)), {}).setdefault(bool(g["reacq_sched_data"]), {})[r["seed"]] = _tpf(r, "ptrack4")
    rel, changed, total, per = [], 0, 0, set()
    for cond, d in by.items():
        seeds = sorted(set(d[False]) & set(d[True]))
        a, b = np.array([d[True][s] for s in seeds]), np.array([d[False][s] for s in seeds])
        rel.append(abs(a.mean() / b.mean() - 1))
        changed += int(np.sum(np.abs(a - b) > 1e-12)); total += len(seeds); per.add(len(seeds))
    put("NumPtSchedMaxPct", 100 * max(rel), "diag_ptrack_sched: max |relative throughput change| of ptrack4 over the conditions", "{:.1f}\\%", rnd="up")
    put("NumPtSchedChanged", changed, "diag_ptrack_sched: frames whose throughput changed", "{:d}")
    put("NumPtSchedTotal", total, "diag_ptrack_sched: paired frames over all conditions", "{:d}")


def results_dev():
    """Held-out (development) results quoted in the text."""
    if (RUNS / "dev_excl.jsonl").exists():
        m, lo, hi, n = _pairs("dev_excl", "aperture", "window", lambda g: g.get("tp_dk") == 0.1)
        put("NumExclAperturePct", pct_ci(m, lo, hi), f"dev_excl dk=0.1, {n} paired frames")
        spec = json.load(open(RUNS / "dev_excl.spec.json"))
        keys = sorted({(g["snr_db"], g.get("tp_dk")) for g in spec["grid"]}, key=lambda k: (k[0], k[1] or 0))
        rels = [_pairs("dev_excl", "aperture", "window", lambda g, k=k: (g["snr_db"], g.get("tp_dk")) == k)[0] for k in keys]
        put("NumExclMinPct", f"${100 * min(rels):+.1f}\\%$", f"dev_excl min over {len(keys)} points")
        put("NumExclMaxPct", f"${100 * max(rels):+.1f}\\%$", f"dev_excl max over {len(keys)} points")


# ---------------------------------------------------------------------------------------------
# evaluation results (pre-specified before the evaluation data were seen; each function runs
# only when its sweep exists)
# ---------------------------------------------------------------------------------------------
def _by_snr(name, bp=None):
    from make_figures_v2 import load_by_snr            # one loader: re-runs, pilot-block filter, merge guard
    return load_by_snr(name, bp)


def _tpf(r, rx):
    return sum(r[rx]["goodbits"]) / (16 * 520)


def _rel(xs, ys):
    """Paired bootstrap of mean(x)/mean(y) - 1."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(x), (4000, len(x)))
    r = x[idx].mean(1) / np.maximum(y[idx].mean(1), 1e-12) - 1
    return x.mean() / max(y.mean(), 1e-12) - 1, np.percentile(r, 2.5), np.percentile(r, 97.5), len(x)


def results_main_add():
    """New receivers on the m_main channels: relative throughput of the proposed receiver against
    each (paired by channel realization), and the perfect-CSI ceilings of the other frames."""
    M = _by_snr("m_main", bp=1)
    A = _by_snr("r_main_add")
    snrs = sorted(s for s in A if s in M)
    def pair(s, rx, ref="track"):
        xs, ys = [], []
        for seed, r in A[s].items():
            a = M[s].get(seed, {})
            if ref in a and rx in r:
                xs.append(_tpf(a, ref)); ys.append(_tpf(r, rx))
        return _rel(xs, ys) if xs else None
    for rx, tag in (("spf-track", "Spf"), ("ofdm-comb", "Comb"), ("zheng", "Zheng")):
        rel = {s: pair(s, rx) for s in snrs}
        hi = [s for s in snrs if s >= 6 and rel[s] is not None]
        put(f"NumOver{tag}MinPct", f"${100 * min(rel[s][0] for s in hi):+.1f}\\%$", f"r_main_add vs m_main track, min over {hi}")
        put(f"NumOver{tag}MaxPct", f"${100 * max(rel[s][0] for s in hi):+.1f}\\%$", f"r_main_add vs m_main track, max over {hi}")
        for s in (8, 12, 16):
            if s in rel and rel[s] is not None:
                m, lo, hh, n = rel[s]
                put(f"NumOver{tag}{ {8: 'Eight', 12: 'Twelve', 16: 'Sixteen'}[s]}Ci", pct_ci(m, lo, hh), f"paired, {n} frames, {s} dB")
        if tag == "Spf":     # smallest SNR from which the proposed receiver is significantly behind at every SNR
            behind = [s for s in hi if all(rel[t][2] < 0 for t in hi if t >= s)]
            put("NumSpfBehindFrom", min(behind), "r_main_add: proposed significantly behind spf-track from this SNR on", "{:d}")
    # perfect-CSI ceilings of the other frames relative to the pilot-sparse frame (same channels)
    for rx, tag in (("genie-sp", "GenieSp"), ("genie-spf-track", "GenieSpf"), ("genie-ofdm-comb", "GenieComb")):
        rel = {s: pair(s, rx, ref="genie") for s in snrs}
        for s in (8, 16, 20):
            if s in rel and rel[s] is not None:
                put(f"Num{tag}{ {8: 'Eight', 16: 'Sixteen', 20: 'Twenty'}[s]}Pct", f"${-100 * rel[s][0] / (1 + rel[s][0]):+.1f}\\%$",
                    f"{rx} relative to genie (pilot-sparse frame), {s} dB")
    zt = {s: np.mean([_tpf(r, "zheng") for r in A[s].values() if "zheng" in r]) for s in snrs}
    put("NumZhengMaxTp", max(zt.values()), "r_main_add zheng, best SNR", "{:.2f}")
    zg = {s: zt[s] / np.mean([_tpf(M[s][k], "genie") for k in A[s] if "zheng" in A[s][k] and "genie" in M[s].get(k, {})])
          for s in snrs}
    put("NumZhengGenieMaxPct", 100 * max(zg.values()), "r_main_add zheng / m_main genie (same channels), best SNR", "{:.0f}\\%")
    # share of data blocks decoded (frame-independent; the superimposed frame has data in all 16 blocks)
    zb = {s: np.mean([b > 0 for r in A[s].values() if "zheng" in r for b in r["zheng"]["goodbits"]]) for s in snrs}
    assert all(len(r["zheng"]["goodbits"]) == 16 for s in snrs for r in A[s].values() if "zheng" in r)
    put("NumZhengBlockMaxPct", 100 * max(zb.values()), f"r_main_add zheng: largest share of data blocks decoded, at {max(zb, key=zb.get)} dB", "{:.0f}\\%", rnd="up")
    put("NumZhengBlockMaxSnr", max(zb, key=zb.get), "r_main_add zheng: SNR of the largest decoded-block share", "{:d}")
    gh = [pair(s, "genie-ofdm-comb", ref="genie")[0] for s in snrs if s >= 8]
    put("NumGenieCombHiMaxPct", max(-100 * g / (1 + g) for g in gh), "genie-ofdm-comb relative to genie, max from 8 dB", "${:+.1f}\\%$", rnd="up")
    g4 = pair(4, "genie-ofdm-comb", ref="genie") if 4 in snrs else None
    if g4 is not None:
        put("NumGenieCombFourPct", f"${-100 * g4[0] / (1 + g4[0]):+.1f}\\%$", "genie-ofdm-comb relative to genie, 4 dB")
    # losses of lock (>= 3 block errors) from 12 dB upward: AFDM (m_main track) and the comb on the same channels,
    # and close pairs among them (true channel of r_main_add = that of m_main, same seeds)
    hi = [s for s in snrs if s >= 12]
    n = lt = lc = lb = cpt = cpall = 0
    for s in hi:
        for k, r in A[s].items():
            a = M[s].get(k, {})
            if "track" not in a or "ofdm-comb" not in r:
                continue
            n += 1
            t, c = sum(a["track"]["blerr"]) >= 3, sum(r["ofdm-comb"]["blerr"]) >= 3
            cp = _close_pair(r["true"])
            lt += t; lc += c; lb += t and c; cpt += t and cp; cpall += cp
    put("NumLolHiFramesAdd", n, f"r_main_add frames at {hi} dB with track and ofdm-comb")
    put("NumLolTrackHi", lt, "m_main track, frames with >= 3 block errors, SNR >= 12")
    put("NumLolCombHi", lc, "r_main_add ofdm-comb, frames with >= 3 block errors, SNR >= 12")
    put("NumLolBothHi", lb, "frames in which both lose lock, SNR >= 12")
    put("NumBurstCloseTrack", cpt, "track lost-lock frames (SNR >= 12) holding a close pair (_close_pair)")
    put("NumCloseBasePct", 100 * cpall / n, "share of all frames (SNR >= 12) holding a close pair", "{:.0f}\\%")


def _close_pair(true, frac=0.1, beta=520 / 512):
    """Two paths, each with at least `frac` of the frame's channel power, closer than one sample in
    delay and than the one-block Doppler resolution 1/beta (subcarrier spacings)."""
    tau, kap, h = (np.asarray(true[k], float) for k in ("tau", "kappa", "h_abs"))
    p = h ** 2 / np.sum(h ** 2)
    return any(p[i] >= frac and p[j] >= frac and abs(tau[i] - tau[j]) < 1 and abs(kap[i] - kap[j]) < 1 / beta
               for i in range(len(tau)) for j in range(i + 1, len(tau)))


def _points(name):
    """Mean throughput per (grid point config, receiver), with the config completed by defaults."""
    from dataclasses import asdict
    from engine import Config
    D0 = asdict(Config())
    spec = json.load(open(RUNS / f"{name}.spec.json"))
    by = {}
    for l in open(RUNS / f"{name}.jsonl"):
        r = json.loads(l)
        if r.get("ok"):
            by.setdefault(r["point"], []).append(r)
    out = []
    for i, g in enumerate(spec["grid"]):
        rs = by.get(i, [])
        c = {**D0, **spec.get("base", {}), **g}
        out.append((c, {rx: float(np.mean([_tpf(r, rx) for r in rs])) for rx in g["receivers"] if rs}, len(rs)))
    return out


def _idx(P, rx, variant=None, **kw):
    """Grid index of the first point that matches kw, runs rx and is of the given variant: None (default
    receiver), "window" (sliding window, re-acquisition every 4 blocks), "fast" (window with re-acquisition
    after every block) or "rate" (Doppler-rate model)."""
    for i, (c, v, n) in enumerate(P):
        if any(c.get(k) != val for k, val in kw.items()):
            continue
        w, mr = c.get("window") is not None, bool(c.get("model_rho"))
        fast = w and c.get("reacq_every") == 1
        if (variant is None and (w or mr)) or (variant == "window" and (not w or fast)) or \
                (variant == "fast" and not fast) or (variant == "rate" and not mr):
            continue
        if rx in v:
            return i
    return None


def _find(P, rx, variant=None, **kw):
    i = _idx(P, rx, variant, **kw)
    return np.nan if i is None else P[i][1][rx]


def _seed_rows(name):
    """{grid index: {seed: row}} over the ok rows of a sweep."""
    by = {}
    for l in open(RUNS / f"{name}.jsonl"):
        r = json.loads(l)
        if r.get("ok"):
            by.setdefault(r["point"], {})[r["seed"]] = r
    return by


def _pair_pts(S, P, a, b):
    """Paired bootstrap of mean(a)/mean(b) - 1, a and b = (rx, variant, kw). Rows of two grid points are
    paired by seed, after checking that they saw the same channel."""
    (ra, va, ka), (rb, vb, kb) = a, b
    ia, ib = _idx(P, ra, va, **ka), _idx(P, rb, vb, **kb)
    common = sorted(set(S[ia]) & set(S[ib]))
    assert len(common) == len(S[ia]) == len(S[ib]), "both points must hold the same frames"
    if ia != ib:
        for s in common:
            ta, tb = S[ia][s]["true"], S[ib][s]["true"]
            assert all(np.allclose(ta[k], tb[k]) for k in ("tau", "kappa", "h_abs")), "paired rows must share the channel"
    return _rel([_tpf(S[ia][s], ra) for s in common], [_tpf(S[ib][s], rb) for s in common])


def results_chan():
    """Operating limits (r_chan, 12 dB): throughput as a share of perfect CSI for every receiver and variant,
    and paired intervals of the proposed receiver against each competitor and of each variant against the
    default receiver (pre-specified before the r_chan results were read)."""
    P, S = _points("r_chan"), _seed_rows("r_chan")
    asa = sorted({c["asa_deg"] for c, v, n in P if c["channel"] == "cluster"})
    rat = lambda rx, var=None, **kw: 100 * _find(P, rx, var, **kw) / _find(P, "genie", None, **kw)
    conds = [(f"Asa{t_}", dict(channel="cluster", asa_deg=a), f"cluster {a} deg") for a, t_ in
             zip(asa, [{0.0: "Zero", 0.25: "Quarter", 0.5: "Half", 1.0: "One", 2.0: "Two", 5.0: "Five"}[a] for a in asa])]
    conds += [(f"Cdl{m.upper()}", dict(channel="cdl-" + m), f"CDL-{m.upper()}") for m in "abcde"]
    conds += [(f"Hst{t_}", dict(channel="hst", hst_dmin=d), f"HST {d} m") for d, t_ in ((50.0, "Fifty"), (10.0, "Ten"), (2.0, "Two"))]
    conds += [(f"Die{t_}", dict(channel="spec", die_frac=fr), f"deaths {fr}") for fr, t_ in ((0.25, "Quarter"), (0.5, "Half"))]
    variants = (("window", "Win"), ("rate", "Rate"), ("fast", "Fast"))
    for tag, kw, lab in conds:
        for rx, nm in (("track", "Track"), ("conv-da", "Conv"), ("ptrack4", "Ptrack")):
            put(f"Num{tag}{nm}Pct", rat(rx, **kw), f"r_chan {lab}: {rx} / genie", "{:.0f}\\%")
            if rx != "track":
                m, lo, hi, n = _pair_pts(S, P, ("track", None, kw), (rx, None, kw))
                put(f"Num{tag}Over{nm}Ci", pct_ci(m, lo, hi), f"r_chan {lab}: track vs {rx}, {n} paired frames")
        for var, nm in variants:
            if _idx(P, "track", var, **kw) is not None:
                put(f"Num{tag}{nm}Pct", rat("track", var, **kw), f"r_chan {lab}: track {var} / genie", "{:.0f}\\%")
                m, lo, hi, n = _pair_pts(S, P, ("track", var, kw), ("track", None, kw))
                put(f"Num{tag}{nm}GainCi", pct_ci(m, lo, hi), f"r_chan {lab}: {var} vs default track, {n} paired frames")
    # crossover: smallest spread at which per-block pilots beat the proposed receiver (default / window)
    cross = [a for a in asa if _find(P, "conv-da", None, channel="cluster", asa_deg=a) > _find(P, "track", None, channel="cluster", asa_deg=a)]
    crossw = [a for a in asa if _find(P, "conv-da", None, channel="cluster", asa_deg=a) > _find(P, "track", "window", channel="cluster", asa_deg=a)]
    put("NumAsaCross", f"{min(cross):g}" if cross else "none", "r_chan smallest ASA with conv-da > track")
    put("NumAsaCrossWin", f"{min(crossw):g}" if crossw else "none", "r_chan smallest ASA with conv-da > track-window")
    put("NumChanTrials", min(n for c, v, n in P), "r_chan frames per point")
    nlos = [dict(channel="cdl-" + m) for m in "abc"]
    put("NumCdlNlosTrackMaxPct", max(rat("track", **kw) for kw in nlos), "r_chan CDL-A..C: max track / genie", "{:.0f}\\%")
    put("NumCdlNlosConvMinPct", min(rat("conv-da", **kw) for kw in nlos), "r_chan CDL-A..C: min conv-da / genie", "{:.0f}\\%")
    hst = [dict(channel="hst", hst_dmin=d) for d in (50.0, 10.0, 2.0)]
    put("NumHstMinTrackPct", min(rat("track", **kw) for kw in hst), "r_chan HST: min track / genie over D_min", "{:.0f}\\%")
    med = [np.median([max(abs(x) for x in r["true"]["drift"]) for r in S[_idx(P, "track", None, **kw)].values()]) for kw in hst]
    put("NumHstDriftMed", max(med), "r_chan HST: largest (over D_min) median over frames of the largest Doppler change in a frame", "{:.2f}")
    # text claim: periodic pilot blocks are in no condition clearly better than BOTH alternatives
    for tag, kw, lab in conds:
        i = _idx(P, "ptrack4", None, **kw)
        s = sorted(S[i]); pt = [_tpf(S[i][k], "ptrack4") for k in s]
        lo_t = _rel(pt, [_tpf(S[i][k], "track") for k in s])[1]
        lo_c = _rel(pt, [_tpf(S[i][k], "conv-da") for k in s])[1]
        assert not (lo_t > 0 and lo_c > 0), f"text says periodic pilots are never clearly best: {lab}"


def results_qam():
    """16-QAM (r_qam). Paired intervals at 12, 16 and 20 dB, fixed before the data were seen (the QPSK points
    8, 12 and 16 dB moved up by the extra SNR that 16-QAM needs)."""
    A = _by_snr("r_qam")
    snrs = sorted(A)
    rxs = ("genie", "track", "conv-da", "genie-conv", "ptrack4", "sp-track", "spf-track")
    assert all(rx in r for s in snrs for r in A[s].values() for rx in rxs), "every receiver on every frame"
    tp = {s: {rx: np.mean([_tpf(r, rx) for r in A[s].values()]) for rx in rxs} for s in snrs}
    put("NumQamTrials", min(len(A[s]) for s in snrs), "r_qam frames per SNR")
    for rx, tag in (("sp-track", "Sp"), ("spf-track", "Spf"), ("conv-da", "Conv"), ("ptrack4", "Ptrack")):
        for s, nm in ((12, "Twelve"), (16, "Sixteen"), (20, "Twenty")):
            if s in A:
                rows = list(A[s].values())
                m, lo, hh, n = _rel([_tpf(r, "track") for r in rows], [_tpf(r, rx) for r in rows])
                put(f"NumQamOver{tag}{nm}Ci", pct_ci(m, lo, hh), f"r_qam track vs {rx}, paired, {n} frames, {s} dB")
    hi = [s for s in snrs if s >= 16]
    put("NumQamGenieRatioMin", min(100 * tp[s]["track"] / tp[s]["genie"] for s in hi), f"r_qam track/genie min over {hi}", "{:.0f}\\%")
    put("NumQamGenieRatioMax", max(100 * tp[s]["track"] / tp[s]["genie"] for s in hi), f"r_qam track/genie max over {hi}", "{:.0f}\\%")
    put("NumQamGainConvPct", 100 * np.mean([tp[s]["track"] / tp[s]["conv-da"] - 1 for s in hi]), f"r_qam mean gain over conv-da, {hi}", "{:.0f}\\%")
    win = [s for s in snrs if tp[s]["track"] > tp[s]["conv-da"]]
    put("NumQamTrackBeatsConvFrom", f"{min(win)}" if win else "never", "r_qam smallest SNR with track > conv-da")
    lose = [s for s in snrs if tp[s]["track"] < tp[s]["conv-da"]]
    put("NumQamConvBetterAt", ", ".join(f"{s}" for s in lose) if lose else "none", "r_qam SNRs with conv-da > track")
    for rx, tag in (("sp-track", "Sp"), ("spf-track", "Spf")):
        rel = [100 * (tp[s]["track"] / tp[s][rx] - 1) for s in snrs]
        # "at least NumQamOverSpMin" (Sec. VI-E): printed on the safe side; the Spf minimum is a range end
        put(f"NumQamOver{tag}Min", min(rel), f"r_qam track vs {rx}, min over {snrs}", "${:+.1f}\\%$", rnd="down" if tag == "Sp" else None)
        put(f"NumQamOver{tag}Max", f"${max(rel):+.1f}\\%$", f"r_qam track vs {rx}, max over {snrs}")
    # --- Added after the data were seen (descriptive; the comparisons above were fixed beforehand) ---
    # Sec. VI-E says "below NumQamTrackBeatsConvFrom dB" and "from ... upward": one crossing
    c = min(win)
    assert set(win) == {s for s in snrs if s >= c} and set(lose) == {s for s in snrs if s < c}, "track vs conv-da: not one crossing"
    # below the crossing, most blocks of the pilot-sparse frame fail even with perfect CSI
    gb = {s: np.mean([np.mean(r["genie"]["blerr"]) for r in A[s].values()]) for s in snrs}
    assert all(gb[s] > 0.5 for s in lose) and all(gb[s] < 0.5 for s in win), "perfect-CSI block errors vs the crossing"
    # Conclusion: below the crossing, "per-block and periodic pilots have the higher throughput"
    assert all(tp[s]["ptrack4"] > tp[s]["track"] for s in lose), "periodic pilots not ahead below the crossing"
    # QPSK (m_main: other channel draws, unpaired bootstrap): below the crossing, the proposed receiver with QPSK carries
    # more than every 16-QAM receiver with an estimated channel; from the crossing upward, 16-QAM carries more
    Mq = _by_snr("m_main", bp=1)
    def unp(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        rng = np.random.default_rng(0)
        r = x[rng.integers(0, len(x), (4000, len(x)))].mean(1) / y[rng.integers(0, len(y), (4000, len(y)))].mean(1) - 1
        return np.percentile(r, 2.5), np.percentile(r, 97.5)
    est = ("track", "conv-da", "ptrack4", "sp-track", "spf-track")
    assert set(lose) <= set(Mq) and {s for s in win if s in Mq}, "QPSK comparison: SNRs missing in m_main"
    for s in lose:
        best = max(est, key=lambda rx: tp[s][rx])
        assert unp([_tpf(r, "track") for r in Mq[s].values()], [_tpf(r, best) for r in A[s].values()])[0] > 0, f"QPSK not ahead at {s} dB"
    for s in (s for s in win if s in Mq):
        assert unp([_tpf(r, "track") for r in A[s].values()], [_tpf(r, "track") for r in Mq[s].values()])[0] > 0, f"16-QAM not ahead at {s} dB"
    # perfect-CSI ceiling of per-block pilots at the highest SNR
    top = max(snrs)
    put("NumQamTopSnr", top, "r_qam highest SNR", "{:d}")
    put("NumQamConvCeilGainPct", 100 * (tp[top]["genie"] / tp[top]["genie-conv"] - 1), f"r_qam genie / genie-conv - 1, {top} dB", "{:.0f}\\%")
    # the tuned first-block pilot is pilot-only (eps = 1, K_f = 1): its frame lacks the data of the pilot block
    pay = {b: max(r["track"]["goodbits"][b] for s in snrs for r in A[s].values()) for b in (0, 1)}
    assert all(max(r["spf-track"]["goodbits"][0] for r in A[s].values()) == 0 for s in snrs), "first block of spf-track carries data"
    put("NumQamPilotDataPct", 100 * pay[0] / (15 * pay[1]), f"payload of the pilot block ({pay[0]} bits) over 15 data blocks ({pay[1]} bits)", "{:.1f}\\%")
    hi2 = [s for s in snrs if s >= 16]
    rs = [100 * (tp[s]["track"] / tp[s]["spf-track"] - 1) for s in hi2]
    put("NumQamOverSpfHiMin", min(rs), f"r_qam track vs spf-track, min over {hi2}", "${:+.1f}\\%$")
    put("NumQamOverSpfHiMax", max(rs), f"r_qam track vs spf-track, max over {hi2}", "${:+.1f}\\%$")
    # Sec. VI-E and Conclusion: from the per-block crossing, periodic pilots (K = 4) stay on par (paired 95% interval
    # of track vs ptrack4 includes zero) up to NumQamPtrackParTo dB, the proposed receiver is ahead above it, and
    # periodic pilots are never clearly ahead there (descriptive)
    par, ahead = [], []
    for s in (x for x in snrs if x >= c):
        rows = list(A[s].values())
        m, lo, hh, n = _rel([_tpf(r, "track") for r in rows], [_tpf(r, "ptrack4") for r in rows])
        assert hh > 0, f"periodic pilots clearly ahead at {s} dB, above the per-block crossing"
        (par if lo <= 0 else ahead).append(s)
    assert par and all(s > max(par) for s in ahead), (par, ahead)
    put("NumQamPtrackParTo", f"{max(par)}", f"r_qam: paired 95% interval of track vs ptrack4 includes zero at {par} (from the crossing, {c} dB); track ahead at {ahead}")
    # Sec. VI-E: median channel NMSE of the superimposed pilot in every block above that of the proposed receiver, on the
    # first frames of r_qam (r_qam_nmse, decisions checked equal), at the SNRs of the held-out perfect-CSI comparison
    from make_figures_v2 import _qam_nmse
    _, nfr, st = _qam_nmse("r_qam_nmse", "r_qam")
    gs = (20, 24)
    gap = [10 * np.log10(st["sp-track"][s][1] / st["track"][s][1]) for s in gs]
    assert min(gap) > 0, gap
    put("NumQamSpNmseEvalGapMin", min(gap), f"r_qam_nmse ({nfr} frames per SNR): median NMSE of sp-track over track (dB), min over {gs}", "{:.1f}")
    put("NumQamSpNmseEvalGapMax", max(gap), f"r_qam_nmse ({nfr} frames per SNR): median NMSE of sp-track over track (dB), max over {gs}", "{:.1f}")


def results_nmse():
    """Channel NMSE (r_nmse; single-shot rows from r_ss_nmse): mean over blocks and frames (Fig. 6(b)), median
    over blocks, and for the proposed receiver the mean over the frames that kept lock (< 3 block errors,
    the paper's definition of a loss of lock)."""
    A = _by_snr("r_nmse")
    W = {4: "Four", 12: "Twelve", 20: "Twenty"}
    db = "\\ensuremath{{{:.1f}}}"
    nfr = {len(rows) for rows in A.values()}
    assert len(nfr) == 1, nfr
    put("NumNmseFrames", nfr.pop(), "r_nmse frames per SNR", "{:d}")
    # every estimator that refits fractional paths on decoded data (all but the single-shot and the
    # integer-grid estimator of Zheng et al.): largest distance of its median NMSE from 12 dB upward to the
    # error of the band-limited delay model with the true path parameters (NumCircMisDb, m_mismatch)
    floor = json.load(open(RUNS / "numbers.json"))["NumCircMisDb"]["value"]
    dev = max(abs(10 * np.log10(np.median([x for r in A[s].values() for x in r["nmse-" + rx] if x is not None])) - floor)
              for rx in ("conv-da", "sp", "sp-track", "track", "ptrack4", "spf-track", "ofdm-comb") for s in A if s >= 12)
    put("NumNmseFloorDevDb", dev, "r_nmse: max |median NMSE - NumCircMisDb| over fractional data-aided estimators, >= 12 dB", "{:.1f}", rnd="up")
    # Sec. VI-C says this level is not a lower bound: at 20 dB every such median lies below it
    assert all(10 * np.log10(np.median([x for r in A[20].values() for x in r["nmse-" + rx] if x is not None])) < floor
               for rx in ("conv-da", "sp", "sp-track", "track", "ptrack4", "spf-track", "ofdm-comb")), "a 20 dB median is above NumCircMisDb"
    for s in (4, 12, 20):
        if s not in A:
            continue
        for rx, tag in (("conv", "Conv"), ("conv-da", "ConvDa"), ("sp", "Sp"), ("zheng", "Zheng"), ("sp-track", "SpTrack"),
                        ("track", "Track"), ("ptrack4", "Ptrack"), ("spf-track", "Spf"), ("ofdm-comb", "Comb")):
            v = [x for r in A[s].values() if "nmse-" + rx in r for x in r["nmse-" + rx] if x is not None]
            if v:
                put(f"NumNmse{tag}{W[s]}", 10 * np.log10(np.mean(v)), f"r_nmse {rx} {s} dB", db)
                put(f"NumNmseMed{tag}{W[s]}", 10 * np.log10(np.median(v)), f"r_nmse {rx} {s} dB, median over blocks", db)
        if s == 4:      # at 4 dB, three block errors mostly reflect noise (perfect CSI fails blocks too), not lost lock
            continue
        rows = [r for r in A[s].values() if "nmse-track" in r]
        assert all(len(r["track"]["blerr"]) == 16 for r in rows)
        keep = [r for r in rows if sum(r["track"]["blerr"]) < 3]
        v = [x for r in keep for x in r["nmse-track"] if x is not None]
        put(f"NumNmseTrackLock{W[s]}", 10 * np.log10(np.mean(v)), f"r_nmse track {s} dB, frames with < 3 block errors", db)
        put(f"NumNmseLol{W[s]}", len(rows) - len(keep), f"r_nmse track {s} dB, frames with >= 3 block errors", "{:d}")


def results_theory_extra():
    """Fig. 3(a): the retention points come from theory_check e4 (a weak path next to a much stronger one), not
    from the single-path trials of e2 (NumAcqTrials)."""
    th = json.load(open(RUNS / "theory_check.json"))
    n = {r["trials"] for r in th["e4"]["rows"]}
    assert len(n) == 1, n
    put("NumRetTrials", n.pop(), "theory_check e4: trials per point (weak path next to a strong one)", "{:d}")


def results_forest_claims():
    """Claims of Sec. VI-C read off Fig. 5 (make_figures_v2.forest_data, proposed relative to the reference, paired):
    the low-latency superimposed pilot trails at 8 dB and is ahead at 12 and 16 dB; the superimposed pilot estimated
    per block falls behind at 8 dB but leads at 16 dB. And the paired gain of the superimposed pilot + tracker at the
    lowest SNR from which it is ahead (NumSpFromSnr, 10 dB, not in Fig. 5)."""
    from make_figures_v2 import forest_data, ready
    if not ready("r_main_add"):
        return
    refs, D = forest_data()
    ll, pb = "Superimposed $+$ tracker, low latency", "Superimposed, no tracker"
    assert D[(ll, 8)][1] > 0 and all(D[(ll, s)][2] < 0 for s in (12, 16)), "low-latency claims: revise Sec. VI-C"
    assert D[(pb, 8)][1] > 0 and D[(pb, 16)][2] < 0, "per-block superimposed claims: revise Sec. VI-C"
    s0 = json.load(open(RUNS / "numbers.json"))["NumSpFromSnr"]["value"]
    M = _by_snr("m_main", bp=1)
    seeds = sorted(sd for sd in M[s0] if "sp-track" in M[s0][sd] and "track" in M[s0][sd])
    m, lo, hh, n = _rel([_tpf(M[s0][sd], "sp-track") for sd in seeds], [_tpf(M[s0][sd], "track") for sd in seeds])
    assert lo > 0, "the superimposed pilot is not clearly ahead at NumSpFromSnr: revise Sec. VI-C"
    put("NumSpFromGainCi", pct_ci(m, lo, hh), f"m_main sp-track vs track at {s0} dB, paired, {n} frames")
    # Sec. VI-C: "as tuned, the pilot in every block waits for the whole frame at every SNR"
    sm = json.load(open(RUNS / "m_main.spec.json"))
    kb = {({**sm["base"], **g}["snr_db"], {**sm["base"], **g}.get("sp_acq_blocks")) for g in sm["grid"]
          if {**sm["base"], **g}.get("Bp", 1) == 1 and "sp-track" in g.get("receivers", [])}
    assert {k for _, k in kb} == {sm["base"]["B"]}, kb


def results_lat():
    """Latency sweep: every configuration against the proposed receiver on the same frames (the first
    trials of m_main at each SNR, paired by seed), and two pilot blocks against one."""
    WORD = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen"}      # LaTeX names cannot hold digits
    L = _by_snr("r_lat")
    M1, M2 = _by_snr("m_main", bp=1), _by_snr("m_main", bp=2)
    nfr = {len(L[s]) for s in L}
    assert len(nfr) == 1, nfr
    put("NumLatFrames", nfr.pop(), "r_lat frames per point")
    ci = {}
    for s in sorted(L):
        tag = {8: "Eight", 12: "Twelve", 16: "Sixteen"}[s]
        seeds = sorted(L[s])
        assert all("track" in M1[s].get(sd, {}) and "track" in M2[s].get(sd, {}) for sd in seeds), s
        for k in (1, 16):
            assert all(f"sp-track{k}" in L[s][sd] for sd in seeds)
            put(f"NumLat{tag}SpK{WORD[k]}", np.mean([_tpf(L[s][sd], f"sp-track{k}") for sd in seeds]), f"r_lat sp-track{k} {s} dB", "{:.3f}")
        for k in (1, 2, 4):
            assert all(f"spf-track{k}" in L[s][sd] for sd in seeds)
            put(f"NumLat{tag}SpfK{WORD[k]}", np.mean([_tpf(L[s][sd], f"spf-track{k}") for sd in seeds]), f"r_lat spf-track{k} {s} dB", "{:.3f}")
        put(f"NumLat{tag}Track", np.mean([_tpf(M1[s][sd], "track") for sd in seeds]),
            f"m_main track {s} dB on the {len(seeds)} r_lat frames", "{:.3f}")
        for rx in sorted({k for r in L[s].values() for k in r if k.startswith(("sp-track", "spf-track"))}):
            assert all(rx in L[s][sd] for sd in seeds), (rx, s)
            m, lo, hh, n = _rel([_tpf(L[s][sd], rx) for sd in seeds], [_tpf(M1[s][sd], "track") for sd in seeds])
            k = int(rx.split("track")[1])
            ci[(s, rx)] = (m, lo, hh)
            put(f"NumLat{tag}{'Sp' if rx.startswith('sp-') else 'Spf'}K{WORD[k]}Ci", pct_ci(m, lo, hh),
                f"r_lat {rx} vs m_main track, {s} dB, {n} paired frames")
        m, lo, hh, n = _rel([_tpf(M2[s][sd], "track") for sd in seeds], [_tpf(M1[s][sd], "track") for sd in seeds])
        ci[(s, "Bp2")] = (m, lo, hh)
        put(f"NumLat{tag}BpTwoCi", pct_ci(m, lo, hh), f"m_main track Bp=2 vs Bp=1, {s} dB, {n} r_lat frames")
    # what Sec. VI-D, the conclusion and the abstract say (revise the text if one fails):
    # at 8 dB no superimposed configuration is ahead, and the pilot in every block trails even over the whole frame;
    # the pilot in the first four blocks comes level there
    assert all(v[0] < 0 and v[1] < 0 for (s, rx), v in ci.items() if s == 8 and rx != "Bp2"), "8 dB: a configuration is ahead"
    assert ci[(8, "sp-track16")][2] < 0 and ci[(8, "spf-track4")][1] < 0 < ci[(8, "spf-track4")][2], "8 dB claims"
    # from 12 dB upward the first-block pilot without latency is ahead, by about the payload of the reserved region
    pay = 16 * 490 / (315 + 15 * 490) - 1          # payload per block 490 bits, pilot block 315 (tab_params)
    assert all(ci[(s, "spf-track1")][1] > 0 and abs(ci[(s, "spf-track1")][0] - pay) < 0.005 for s in (12, 16)), "12/16 dB spf"
    # without latency, the pilot in every block is level at 12 dB and ahead at 16 dB
    assert ci[(12, "sp-track1")][1] < 0 < ci[(12, "sp-track1")][2] and ci[(16, "sp-track1")][1] > 0, "sp-track1 claims"
    # a second pilot block never helps
    assert all(ci[(s, "Bp2")][1] < 0 for s in L), "Bp = 2 helps somewhere"


def results_cg():
    M = _by_snr("m_main", bp=1)
    spec = json.load(open(RUNS / "r_cg.spec.json"))
    acc = {}
    for l in open(RUNS / "r_cg.jsonl"):
        r = json.loads(l)
        if not r.get("ok"):
            continue
        g = spec["grid"][r["point"]]
        a = M.get(g["snr_db"], {}).get(r["seed"], {})
        if "track" in a:
            acc.setdefault((g["snr_db"], g["cg_iters"]), []).append((_tpf(r, "track"), _tpf(a, "track")))
    for (s, k), v in acc.items():
        if k in (8, 16) and s in (8, 12, 16):
            x, y = zip(*v)
            m, lo, hh, n = _rel(x, y)
            put(f"NumCgK{ {8: 'Eight', 16: 'Sixteen'}[k]}At{ {8: 'Eight', 12: 'Twelve', 16: 'Sixteen'}[s]}", pct_ci(m, lo, hh),
                f"r_cg K={k}, {s} dB, {n} frames paired with m_main")
    # operation counts and mean throughput changes as listed in Table tab:cx (same functions)
    from make_figures_v2 import cx_counts, cg_throughput
    C, T = cx_counts(), cg_throughput()
    S = sorted(C)
    put("NumCxFrames", C[S[0]]["frames"], "frames of the operation counts (first r_nmse frames, in r_cg)")
    put("NumCxDetDirectMin", min(C[s]["det_d"] for s in S), "tab_cx direct detection, M cmult/block, min over SNR", "{:.0f}")
    put("NumCxDetDirectMax", max(C[s]["det_d"] for s in S), "tab_cx direct detection, max over SNR", "{:.0f}")
    put("NumCxDetCgMax", max(C[s]["det_c"] for s in S), "tab_cx CG detection K=16, max over SNR", "{:.2f}", rnd="up")
    put("NumCxCgRatio", min(C[s]["det_d"] / C[s]["det_c"] for s in S), "direct / CG detection, min over SNR", "{:.0f}")
    put("NumCxRestMin", min(C[s]["refit"] + C[s]["reacq"] for s in S), "refit + re-acquisition (direct), min", "{:.0f}")
    put("NumCxRestMax", max(C[s]["refit"] + C[s]["reacq"] for s in S), "refit + re-acquisition (direct), max", "{:.0f}")
    put("NumCxTotalRatio", min((C[s]["det_d"] + C[s]["refit"] + C[s]["reacq"]) / (C[s]["det_c"] + C[s]["refit_c"] + C[s]["reacq_c"]) for s in S),
        "whole receiver, direct / CG K=16, min over SNR", "{:.0f}", rnd="down")
    put("NumCgMaxAbsPct", max(abs(v) for v, _ in T.values()), "max |mean throughput change| over K_cg and SNR (tab_cx)", "{:.2f}\\%", rnd="up")


def write():
    lines = ["% GENERATED by make_numbers_v2.py -- do not edit\n"]
    for k in sorted(NUM):
        lines.append("\\newcommand{\\%s}{%s}\n" % (k, NUM[k]["tex"]))
    OUT.write_text("".join(lines))
    json.dump({k: {"tex": v["tex"], "source": v["source"],
                   **({"value": v["value"]} if isinstance(v["value"], (int, float)) else {})} for k, v in NUM.items()},
              open(RUNS / "numbers_v2.json", "w"), indent=1)
    print(f"{len(NUM)} macros -> {OUT}")


if __name__ == "__main__":
    analytic()
    results_dev()
    results_tuning()
    results_mcheck()
    results_diag_grid()
    results_robust()
    results_forest_claims()
    results_theory_extra()
    results_qam_diag()
    results_ptrack_sched()
    results_zheng_var()
    for fn, src in ((results_main_add, "r_main_add"), (results_chan, "r_chan"), (results_qam, "r_qam"),
                    (results_nmse, "r_nmse"), (results_lat, "r_lat"), (results_cg, "r_cg")):
        from make_figures_v2 import ready
        if ready(src):
            fn()
        elif (RUNS / f"{src}.jsonl").exists():
            print(f"{src}: incomplete (or a re-run of it is), its macros are not written")
    write()
