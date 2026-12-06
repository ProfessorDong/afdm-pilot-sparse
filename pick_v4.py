"""Held-out selection of the baseline configurations (rules fixed before the results were seen).

Inputs (held-out seeds): runs/dev_spf.jsonl (first-block superimposed pilot: eps, K, M) and, for Zheng et al.,
runs/dev_zheng_post*.jsonl (re-tuned 2026-12-03 with noise-only LMMSE weights after the first iteration: iterations,
eps, M, threshold k; see pick_zheng). The earlier Zheng tuning (dev_zheng, dev_zheng_ext, dev_zheng_iter*, dev_zheng20)
is superseded (runs/superseded/).

Rule, applied at every tuning SNR (4, 8, 12, 16, 20 dB):
  1. maximize the mean throughput over the held-out frames;
  2. configurations within 0.1 % of the maximum are ties; ties are broken toward the
     configuration that is more robust for the competitor: more superimposed blocks K,
     then fewer pilot chirps M, then a larger pilot fraction eps (Zheng: larger eps,
     then fewer chirps M).
Evaluation SNRs use the nearest tuning SNR (the lower one at ties).
Grid extensions on the same held-out seeds (boundary rule): dev_spf_ext (eps 0.7, 0.85 at 4 and 8 dB),
dev_qam_sp_ext (16-QAM, superimposed pilot in every block: eps 0.4, 0.5, 0.7 at 18 and 24 dB).
Pilot chirps M (one chirp in dev_spf and dev_qam_sp): dev_qam_m adds M = 2, 4 for the 16-QAM superimposed
pilot in every block with K_a = 4 and 16 over the whole eps grid (with M = 1, K_a = 1 never beat K_a = 4), and for the
16-QAM first-block pilot at its chosen (eps, K); dev_spf_m does the same for the QPSK first-block pilot at
4, 8 and 12 dB (at 16 and 20 dB it reaches the largest possible throughput with M = 1). At 8 dB, M = 2 won
(+0.8%), so dev_spf_m8 re-optimizes eps and K with M = 2 (coordinate search). With 16-QAM, M = 2 won for the
first-block pilot at 10, 18 and 24 dB, so dev_qam_m2 re-optimizes its eps and K with M = 2 there (same
coordinate search). At 10 dB, K moved from 2 to 1, so dev_qam_m3 adds M = 4 at the new (eps, K). The latency picks (per acquisition length K) keep M = 1 for the first-block pilot.
"python pick_v4.py spf" recomputes only the first-block pick and keeps the other entries of pick_v4.json.
M = 4 is the largest number of superimposed pilot chirps whose windows stay disjoint (N/M >= |W|),
and eps = 1 (a pilot-only block) is the largest pilot fraction: these edges are feasibility limits.
Writes runs/pick_v4.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent / "runs"
B, TB = 16, 520
TUNE = (4, 8, 12, 16, 20)


def load(name):
    spec = json.load(open(RUNS / f"{name}.spec.json"))
    rows = [json.loads(l) for l in open(RUNS / f"{name}.jsonl")]
    return spec, rows


def wait_complete(name, timeout_h=4.0):
    """An extension sweep whose spec exists must be complete before a pick uses it (the queue may
    reach this script while an extension still runs)."""
    import time
    spec_f = Path(__file__).resolve().parent / "specs" / f"{name}.json"
    if not spec_f.exists():
        return False
    s = json.load(open(spec_f))
    need = sum(g.get("trials", s["trials"]) for g in s["grid"])
    t0 = time.time()
    while True:
        f = RUNS / f"{name}.jsonl"
        n = sum(1 for l in open(f) if json.loads(l).get("ok")) if f.exists() else 0
        if n >= need:
            return True
        if time.time() - t0 > timeout_h * 3600:
            raise SystemExit(f"{name}: {n}/{need} rows after {timeout_h} h")
        time.sleep(60)


def load_all(name, extensions):
    """(spec, row) pairs of a sweep and of its extensions (same held-out seeds)."""
    spec, rows = load(name)
    out = [(spec, r) for r in rows]
    for e in extensions:
        if wait_complete(e):
            s2, r2 = load(e)
            out += [(s2, r) for r in r2]
    return out


def tp(r, rx):
    return sum(r[rx]["goodbits"]) / (B * TB)


def pick_spf():
    acc = defaultdict(list)          # (snr, eps, K, M) -> throughputs
    for spec, r in load_all("dev_spf", ["dev_spf_ext", "dev_spf_m", "dev_spf_m8"]):
        if not r.get("ok"):
            continue
        g = spec["grid"][r["point"]]
        for rx in g["receivers"]:
            K = int(rx[len("spf-track"):])
            acc[(g["snr_db"], g["spf_eps"], K, g["spf_M"])].append(tp(r, rx))
    out = {}
    for s in TUNE:
        cand = {k: np.mean(v) for k, v in acc.items() if k[0] == s}
        n = {k: len(acc[k]) for k in cand}
        best = max(cand.values())
        ties = [k for k, v in cand.items() if v >= best * (1 - 1e-3)]
        ties.sort(key=lambda k: (-k[2], k[3], -k[1]))
        e = ties[0]
        out[s] = {"spf_eps": e[1], "spf_K": e[2], "spf_M": e[3], "tp": float(cand[e]), "frames": n[e],
                  "best": float(best), "n_ties": len(ties)}
    return out


# ---- Zheng et al.: re-tuned on 2026-12-03 with noise-only LMMSE weights after the first iteration ----------------
# Their eq. (29) keeps the effective-noise variance of their Lemma 2 (data counted as noise, Config.zh_noise "lemma2")
# in the later iterations, whereas their threshold (21) assumes the detected data removed. The first evaluation used eq. (29); the held-out check dev_zheng_var
# found the noise-only reading ("post"), which their threshold (21) assumes after the first iteration, better at
# 8 and 12 dB and never significantly worse. All choices below are made on held-out frames by rules fixed before
# the sweeps ran (zheng_post.py runs the stages; this function re-derives every decision from the recorded rows).
ZH_NOISE = "post"
ZH_SEED0 = 920001                                     # the held-out frames of the earlier tuning
ZH_ITERS = (0, 1, 2, 3, 5, 8, 12, 20, 30, 40)
ZH_ITER_CFG = (12, 0.5, 4)                            # (SNR, eps, M) of the iteration check, as before
ZH_EPS = {4: (0.1, 0.2, 0.3, 0.4, 0.5), 8: (0.1, 0.2, 0.3, 0.4, 0.5), 12: (0.1, 0.2, 0.3, 0.4, 0.5),
          16: (0.3, 0.4, 0.5, 0.6, 0.7), 20: (0.3, 0.4, 0.5, 0.6, 0.7)}
ZH_LADDER = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)   # boundary extensions step along this ladder
ZH_M = (1, 2, 4)                                      # M = 4: the largest M dividing N with disjoint pilot windows
ZH_K = (2.0, 3.0, 4.0)                                # threshold coefficient; 3 is the published value
ZH_K_LADDER = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)         # line search of k in steps of 1 (k = 0 keeps every cell).
# Rule added on 2026-12-05, before its sweeps ran: a k on the edge of the values tried at its (eps, M) is
# extended like every other grid (zh_k_line); if k moves, one coordinate step re-tunes (eps, M) at the new k
# and the line search repeats there. Ties within 0.1% keep the incumbent.


def zh_tune_sweeps():
    """Every (eps, M) tuning sweep of the post variant declared in specs/: the grid, its boundary extensions and the
    coordinate step at a changed threshold (the iteration check and the threshold check are read separately)."""
    return sorted(f.stem for f in (Path(__file__).resolve().parent / "specs").glob("dev_zheng_post*.json")
                  if f.stem not in ("dev_zheng_post_iter", "dev_zheng_post_k"))


def _complete_rows(name):
    """Rows of a sweep whose spec is declared in specs/, or None if the sweep is absent or incomplete."""
    spec_f = Path(__file__).resolve().parent / "specs" / f"{name}.json"
    if not spec_f.exists() or not (RUNS / f"{name}.jsonl").exists():
        return None
    spec = json.load(open(spec_f))
    rows = [json.loads(l) for l in open(RUNS / f"{name}.jsonl")]
    if sum(1 for r in rows if r.get("ok")) < sum(g.get("trials", spec["trials"]) for g in spec["grid"]):
        return None
    return [({**spec["base"], **spec["grid"][r["point"]]}, r) for r in rows if r.get("ok")]


def zh_pick_iters():
    rows = _complete_rows("dev_zheng_post_iter")
    if rows is None:
        return None, None
    acc = defaultdict(list)
    for g, r in rows:
        assert g["zh_noise"] == ZH_NOISE and (g["snr_db"], g["zh_eps"], g["zh_M"]) == ZH_ITER_CFG
        acc[g["zh_iters"]].append(tp(r, "zheng"))
    chk = {int(k): float(np.mean(v)) for k, v in sorted(acc.items())}
    best = max(chk.values())
    return min(k for k, v in chk.items() if v >= best * (1 - 1e-3)), chk    # fewest iterations within the tie band


def zh_grid(k=3.0, iters=None):
    """(snr, eps, M) -> throughputs at threshold k, from every complete tuning sweep of the post variant."""
    acc = defaultdict(list)
    for name in zh_tune_sweeps():
        rows = _complete_rows(name)
        for g, r in rows or []:
            if g.get("zh_k", 3.0) != k:
                continue
            assert g["zh_noise"] == ZH_NOISE and g["zh_iters"] == iters, (name, g)
            acc[(g["snr_db"], g["zh_eps"], g["zh_M"])].append(tp(r, "zheng"))
    return acc


def zh_pick_point(acc, s):
    """Best mean at SNR s; ties within 0.1% go to the larger eps, then to fewer chirps (the earlier rule).
    Returns the pick, its statistics and the eps values still to try if the pick lies on the edge of the grid."""
    cand = {key: np.mean(v) for key, v in acc.items() if key[0] == s}
    best = max(cand.values())
    ties = sorted([key for key, v in cand.items() if v >= best * (1 - 1e-3)], key=lambda key: (-key[1], key[2]))
    e = ties[0]
    tried = sorted({key[1] for key in cand})
    nxt = []
    if e[1] == tried[0] and tried[0] != ZH_LADDER[0]:
        nxt.append(ZH_LADDER[ZH_LADDER.index(tried[0]) - 1])
    if e[1] == tried[-1] and tried[-1] != ZH_LADDER[-1]:
        nxt.append(ZH_LADDER[ZH_LADDER.index(tried[-1]) + 1])
    return e, {"zh_eps": e[1], "zh_M": e[2], "tp": float(cand[e]), "frames": len(acc[e]), "best": float(best),
               "n_ties": len(ties)}, nxt


def zh_pick_k(picks, iters):
    """Threshold coefficient at each pick: k in ZH_K on the same frames; ties within 0.1% keep the published 3."""
    rows = _complete_rows("dev_zheng_post_k")
    if rows is None:
        return None
    acc = defaultdict(list)
    for g, r in rows:
        assert g["zh_noise"] == ZH_NOISE and g["zh_iters"] == iters
        acc[(g["snr_db"], g["zh_k"])].append(tp(r, "zheng"))
    g3 = zh_grid(3.0, iters)
    out = {}
    for s, p in picks.items():
        acc[(s, 3.0)] = g3[(s, p["zh_eps"], p["zh_M"])]
        cand = {k: float(np.mean(acc[(s, k)])) for k in ZH_K if (s, k) in acc}
        best = max(cand.values())
        out[s] = 3.0 if cand[3.0] >= best * (1 - 1e-3) else max(cand, key=cand.get)
        out[f"tp_{s}"] = cand
    return out


def zh_k_means(s, e, M, iters):
    """Mean held-out throughput at (s, eps, M) for every k tried there, over every Zheng tuning sweep (a frame that
    two sweeps ran at the same point counts once: same seed, same configuration, same result)."""
    acc = defaultdict(dict)
    for name in zh_tune_sweeps() + ["dev_zheng_post_k"]:
        for g, r in _complete_rows(name) or []:
            if (g["snr_db"], g["zh_eps"], g["zh_M"]) == (s, e, M):
                assert g["zh_noise"] == ZH_NOISE and g["zh_iters"] == iters, (name, g)
                acc[g.get("zh_k", 3.0)][r["seed"]] = tp(r, "zheng")
    return {k: float(np.mean(list(v.values()))) for k, v in acc.items()}


def zh_k_line(s, e, M, k, iters):
    """Line search of k at (s, eps, M) from the incumbent k along ZH_K_LADDER: move to the better neighbor if it
    beats the incumbent by more than 0.1%, until neither does. Returns (k, means, neighbors still to run)."""
    while True:
        means = zh_k_means(s, e, M, iters)
        i = ZH_K_LADDER.index(k)
        nb = [ZH_K_LADDER[j] for j in (i - 1, i + 1) if 0 <= j < len(ZH_K_LADDER)]
        missing = [x for x in nb if x not in means]
        if missing:
            return k, means, missing
        better = [x for x in nb if means[x] > means[k] * (1 + 1e-3)]
        if not better:
            return k, means, []
        k = max(better, key=means.get)


def zh_k_settle(out, iters):
    """Apply the k line search at every tuning SNR (at most three rounds of line search + coordinate step).
    Updates out in place; returns the runs still needed ({snr: ...}), empty when every choice is settled."""
    todo = {}
    for s in TUNE:
        for _ in range(3):
            e, M, k = out[s]["zh_eps"], out[s]["zh_M"], out[s]["zh_k"]
            k2, means, missing = zh_k_line(s, e, M, k, iters)
            out[s]["k_line"] = {f"{x:g}": v for x, v in sorted(means.items())}
            if missing:
                todo[s] = {"zh_eps": e, "zh_M": M, "zh_k": missing}
                break
            if k2 == k:
                break
            acc_k = zh_grid(k2, iters)
            if any((s, x, m) not in acc_k for x in ZH_EPS[s] for m in ZH_M):
                todo[s] = {"grid_at_k": k2}
                break
            _, info, nxt = zh_pick_point(acc_k, s)
            assert not nxt, f"{s} dB (k = {k2}): pick on the edge of the eps grid; extend it ({nxt})"
            out[s].update(info)
            out[s]["zh_k"] = k2
        else:
            raise SystemExit(f"{s} dB: k not settled after three rounds")
    return todo


def pick_zheng():
    iters, chk = zh_pick_iters()
    assert iters is not None, "dev_zheng_post_iter incomplete"
    acc = zh_grid(3.0, iters)
    out, k_of = {}, {}
    for s in TUNE:
        e, info, nxt = zh_pick_point(acc, s)
        assert not nxt, f"{s} dB: pick on the edge of the eps grid; extend it ({nxt})"
        out[s] = info
    ks = zh_pick_k(out, iters)
    assert ks is not None, "dev_zheng_post_k incomplete"
    for s in TUNE:
        k_of[s] = ks[s]
        if ks[s] != 3.0:                  # one coordinate step: re-tune (eps, M) at the new threshold
            acc_k = zh_grid(ks[s], iters)
            e, info, nxt = zh_pick_point(acc_k, s)
            assert not nxt, f"{s} dB (k = {ks[s]}): pick on the edge of the eps grid; extend it ({nxt})"
            out[s] = info
        out[s]["zh_k"] = ks[s]
        out[s]["k_check"] = ks[f"tp_{s}"]
    todo = zh_k_settle(out, iters)
    if todo:
        out["to_run"] = todo                      # zheng_post.py stage E runs these, then calls pick_zheng again
    out["iteration_check_12dB_eps0.5_M4"] = chk
    out["zh_iters"] = iters
    out["zh_noise"] = ZH_NOISE
    return out


def pick_latency():
    """Per acquisition length K: the held-out best configuration of the superimposed pilot in
    every block (sp-track{K}; eps and M from tune_v2, tune_v3, tune_v5) and of the first-block
    superimposed pilot (spf-track{K}; eps and M from dev_spf). Same tie rule (fewer M, larger eps)."""
    acc = defaultdict(list)
    for name in ("tune_v2", "tune_v3", "tune_v5"):
        spec, rows = load(name)
        for r in rows:
            if not r.get("ok"):
                continue
            g = spec["grid"][r["point"]]
            for rx in g["receivers"]:
                if rx.startswith("sp-track") and rx[8:].isdigit():
                    acc[("all", g["snr_db"], int(rx[8:]), g.get("spt_eps"), g.get("spt_M", 1))].append(tp(r, rx))
    if (RUNS / "dev_spf.jsonl").exists():
        for spec, r in load_all("dev_spf", ["dev_spf_ext"]):
            if not r.get("ok"):
                continue
            g = spec["grid"][r["point"]]
            for rx in g["receivers"]:
                acc[("first", g["snr_db"], int(rx[len("spf-track"):]), g["spf_eps"], g["spf_M"])].append(tp(r, rx))
    out = {}
    for kind in ("all", "first"):
        for s in TUNE:
            for K in sorted({k[2] for k in acc if k[0] == kind and k[1] == s}):
                cand = {k: np.mean(v) for k, v in acc.items() if k[0] == kind and k[1] == s and k[2] == K}
                best = max(cand.values())
                ties = sorted([k for k, v in cand.items() if v >= best * (1 - 1e-3)], key=lambda k: (k[4], -k[3]))
                e = ties[0]
                out.setdefault(kind, {}).setdefault(str(s), {})[str(K)] = {"eps": e[3], "M": e[4], "tp": float(cand[e]),
                                                                            "frames": len(acc[e])}
    return out


def pick_qam():
    """16-QAM (held-out, runs/dev_qam_sp and its extensions): at each tuning SNR, the best (eps, K, M)
    of the superimposed pilot in every block and of the first-block superimposed pilot; ties as
    above (more blocks K, then fewer chirps M, then a larger eps)."""
    acc = defaultdict(list)
    for spec, r in load_all("dev_qam_sp", ["dev_qam_sp_ext", "dev_qam_m", "dev_qam_m2", "dev_qam_m3"]):   # eps above 0.3 (boundary rule); M
        if not r.get("ok"):
            continue
        g = spec["grid"][r["point"]]
        for rx in g["receivers"]:
            if rx.startswith("spf-track"):
                acc[("first", g["snr_db"], int(rx[9:]), g["spf_eps"], g.get("spf_M", 1))].append(tp(r, rx))
            else:
                acc[("all", g["snr_db"], int(rx[8:]), g["spt_eps"], g.get("spt_M", 1))].append(tp(r, rx))
    out = {}
    for kind in ("all", "first"):
        for s in sorted({k[1] for k in acc}):
            cand = {k: np.mean(v) for k, v in acc.items() if k[0] == kind and k[1] == s}
            best = max(cand.values())
            ties = sorted([k for k, v in cand.items() if v >= best * (1 - 1e-3)], key=lambda k: (-k[2], k[4], -k[3]))
            e = ties[0]
            out.setdefault(kind, {})[str(s)] = {"K": e[2], "eps": e[3], "M": e[4], "tp": float(cand[e]),
                                                "frames": len(acc[e]), "best": float(best), "n_ties": len(ties)}
    return out


def nearest(s):
    return min(TUNE, key=lambda t: (abs(t - s), t))


if __name__ == "__main__":
    import sys
    parts = {"spf": lambda: pick_spf() if (RUNS / "dev_spf.jsonl").exists() else None,
             "zheng": lambda: pick_zheng() if (RUNS / "dev_zheng_post_iter.jsonl").exists() else None,
             "latency": pick_latency,
             "qam": lambda: pick_qam() if (RUNS / "dev_qam_sp.jsonl").exists() else None}
    only = sys.argv[1:]
    assert set(only) <= set(parts), f"parts: {sorted(parts)}"
    res = json.load(open(RUNS / "pick_v4.json")) if only else {}
    res["rule"] = __doc__.strip().splitlines()[0]
    for k, f in parts.items():
        if not only or k in only:
            res[k] = f()
    assert not (res.get("zheng") or {}).get("to_run"), f"Zheng et al. not settled: {res['zheng']['to_run']}"
    json.dump(res, open(RUNS / "pick_v4.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
