"""Re-tuning and re-evaluation of the Zheng et al. baseline with noise-only LMMSE weights after the first iteration
(Config.zh_noise = "post"), decided on 2026-12-03 after the held-out check dev_zheng_var. The rules are fixed in
pick_v4.py (pick_zheng and its helpers) before any of these sweeps ran; this driver only runs the stages in order:

  A. iterations: dev_zheng_post_iter at (12 dB, eps 0.5, M 4), zh_iters in ZH_ITERS -> fewest within 0.1 % of best.
  B. (eps, M): dev_zheng_post on the held-out frames of the earlier tuning (seed0 920001, 40 frames), eps per SNR
     from ZH_EPS, M in {1, 2, 4}, k = 3; picks on the edge of the eps grid extend it along ZH_LADDER
     (dev_zheng_post_ext1..3, same frames).
  C. threshold: dev_zheng_post_k, k in {2, 4} at each pick (k = 3 already run); if k changes at an SNR, one
     coordinate step re-tunes (eps, M) there at the new k (dev_zheng_post_kgrid, extensions as in B).
  D. evaluation re-runs on the evaluated frames (seed0 1; channels asserted equal when substituted):
     diag_zheng_frac_post, diag_zheng_int_post (20 dB, held-out diagnostics; same seeds as the earlier pair
     diag_zheng_frac/int, archived in runs/superseded/), r_main_zheng (r_main_add, 200 frames per SNR) and
     r_nmse_zheng (r_nmse, 100 frames per SNR).

  E. threshold edge (rule added 2026-12-05 before its sweeps ran; pick_v4.zh_k_line): where k lies on the edge
     of the values tried at its (eps, M), a line search along ZH_K_LADDER (dev_zheng_post_kline<n>) and, where k
     moves, a coordinate step of (eps, M) at the new k (dev_zheng_post_kgrid<snr>_k<k>); then D for the new picks.

Every sweep runs through run_sweep.py (or diag_grid.py for the integer-grid diagnostic) as a subprocess with one
BLAS thread per worker. Usage: python zheng_post.py [stage ...]   (default: A B C D; E settles the threshold, then D again)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPECS, RUNS = ROOT / "specs", ROOT / "runs"
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
BASE = {"B": 16, "Bp": 1, "coded": True, "decision": "decoded", "P_max": 8, "frac_delay": True, "reacq_every": 4,
        "zh_noise": "post"}


def log(msg):
    print(msg, flush=True)
    with open(RUNS / "zheng_post.log", "a") as f:
        f.write(msg + "\n")


def write_spec(name, grid, trials=40, seed0=None, base=None, extra=None):
    import pick_v4
    spec = {"name": name, "trials": trials, "procs": 18, "seed0": pick_v4.ZH_SEED0 if seed0 is None else seed0,
            "seed_by": "snr", "base": dict(BASE if base is None else base), "grid": grid, **(extra or {})}
    f = SPECS / f"{name}.json"
    if f.exists():
        assert json.load(open(f)) == spec, f"{name}: a different spec already exists"
    else:
        json.dump(spec, open(f, "w"), indent=1)
    return f


def run(name, driver="run_sweep.py"):
    log(f"running {name}")
    r = subprocess.run([sys.executable, str(ROOT / driver), str(SPECS / f"{name}.json")], cwd=ROOT, env=ENV)
    assert r.returncode == 0, f"{name}: exit {r.returncode}"
    log(f"done {name}")


def stage_a():
    import pick_v4
    s, eps, M = pick_v4.ZH_ITER_CFG
    write_spec("dev_zheng_post_iter", [{"snr_db": s, "zh_eps": eps, "zh_M": M, "zh_iters": i, "receivers": ["zheng"]}
                                       for i in pick_v4.ZH_ITERS])
    run("dev_zheng_post_iter")
    iters, chk = pick_v4.zh_pick_iters()
    log(f"A: iteration check {chk} -> {iters} iterations")
    return iters


def tune(prefix, snrs, iters, k, eps_of):
    """Grid at the given SNRs, then boundary extensions until every pick is interior (at most three rounds)."""
    import pick_v4
    extra_k = {} if k == 3.0 else {"zh_k": k}
    write_spec(prefix, [{"snr_db": s, "zh_eps": e, "zh_M": M, "zh_iters": iters, **extra_k, "receivers": ["zheng"]}
                        for s in snrs for e in eps_of(s) for M in pick_v4.ZH_M])
    run(prefix)
    for n in (1, 2, 3):
        acc = pick_v4.zh_grid(k, iters)
        todo = {}
        for s in snrs:
            _, info, nxt = pick_v4.zh_pick_point(acc, s)
            log(f"{prefix}: {s} dB pick {info}" + (f", edge -> try eps {nxt}" if nxt else ""))
            if nxt:
                todo[s] = nxt
        if not todo:
            return
        name = f"{prefix}_ext{n}"
        write_spec(name, [{"snr_db": s, "zh_eps": e, "zh_M": M, "zh_iters": iters, **extra_k, "receivers": ["zheng"]}
                          for s, es in sorted(todo.items()) for e in es for M in pick_v4.ZH_M])
        run(name)
    raise SystemExit(f"{prefix}: picks still on the grid edge after three extensions")


def stage_b(iters):
    import pick_v4
    tune("dev_zheng_post", pick_v4.TUNE, iters, 3.0, lambda s: pick_v4.ZH_EPS[s])


def stage_c(iters):
    import pick_v4
    acc = pick_v4.zh_grid(3.0, iters)
    picks = {s: pick_v4.zh_pick_point(acc, s)[1] for s in pick_v4.TUNE}
    write_spec("dev_zheng_post_k", [{"snr_db": s, "zh_eps": p["zh_eps"], "zh_M": p["zh_M"], "zh_iters": iters,
                                     "zh_k": k, "receivers": ["zheng"]}
                                    for s, p in picks.items() for k in pick_v4.ZH_K if k != 3.0])
    run("dev_zheng_post_k")
    ks = pick_v4.zh_pick_k(picks, iters)
    log(f"C: threshold check {ks}")
    changed = {s: ks[s] for s in pick_v4.TUNE if ks[s] != 3.0}
    for k in sorted(set(changed.values())):
        snrs = [s for s, v in changed.items() if v == k]
        tried = {s: sorted({key[1] for key in acc if key[0] == s}) for s in snrs}
        tune("dev_zheng_post_kgrid" if len(set(changed.values())) == 1 else f"dev_zheng_post_kgrid{int(k)}",
             snrs, iters, k, lambda s: tried[s])


def stage_d():
    import pick_v4
    r = subprocess.run([sys.executable, str(ROOT / "pick_v4.py"), "zheng"], cwd=ROOT, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    P = json.load(open(RUNS / "pick_v4.json"))["zheng"]
    log(f"D: final picks {json.dumps(P)}")
    iters = P["zh_iters"]

    def zh(s):
        p = P[str(pick_v4.nearest(s))]
        return {"zh_eps": p["zh_eps"], "zh_M": p["zh_M"], "zh_iters": iters, "zh_k": p["zh_k"], "zh_noise": "post"}

    for old, new, driver in (("diag_zheng_frac", "diag_zheng_frac_post", "run_sweep.py"),
                             ("diag_zheng_int", "diag_zheng_int_post", "diag_grid.py")):
        src = RUNS / f"{old}.spec.json"   # the earlier pair is archived in runs/superseded/
        o = json.load(open(src if src.exists() else RUNS / "superseded" / f"{old}.spec.json"))
        base = {k: v for k, v in o["base"].items() if not k.startswith("zh_")}
        grid = [{**{k: v for k, v in g.items() if not k.startswith("zh_")}, **zh(g["snr_db"])} for g in o["grid"]]
        extra = {k: v for k, v in o.items() if k in ("patch", "note")}
        extra["note"] = f"held-out; re-run of {old} with the re-tuned noise-only variant (zheng_post.py)"
        write_spec(new, grid, trials=o["trials"], seed0=o["seed0"], base=base, extra=extra)
        run(new, driver)
    for old, new in (("r_main_add", "r_main_zheng"), ("r_nmse", "r_nmse_zheng")):
        o = json.load(open(RUNS / f"{old}.spec.json"))
        grid = []
        for g in o["grid"]:
            if "zheng" not in g.get("receivers", []):
                continue
            keep = {k: v for k, v in g.items() if k != "receivers" and not k.startswith("zh_")}
            grid.append({**keep, **zh(g["snr_db"]), "receivers": ["zheng"]})
        write_spec(new, grid, trials=o["trials"], seed0=o["seed0"], base=dict(o["base"]),
                   extra={"note": f"re-run of the zheng rows of {old} (same frames) with the re-tuned noise-only "
                                  "variant (zheng_post.py)"})
        run(new)



def stage_e(iters):
    """Settle the threshold coefficient (pick_v4.zh_k_settle): run the line-search points and coordinate steps it
    asks for until it asks for none."""
    import importlib
    import pick_v4
    for n in range(1, 7):
        importlib.reload(pick_v4)
        todo = pick_v4.pick_zheng().get("to_run")
        if not todo:
            log("E: every threshold choice is settled")
            return
        log(f"E{n}: to run {todo}")
        line = [(s, t) for s, t in sorted(todo.items()) if "zh_k" in t]
        if line:
            name = f"dev_zheng_post_kline{n}"
            write_spec(name, [{"snr_db": s, "zh_eps": t["zh_eps"], "zh_M": t["zh_M"], "zh_iters": iters, "zh_k": k,
                               "receivers": ["zheng"]} for s, t in line for k in t["zh_k"]])
            run(name)
        for s, t in sorted(todo.items()):
            if "grid_at_k" in t:
                k = t["grid_at_k"]
                tune(f"dev_zheng_post_kgrid{s}_k{k:g}".replace(".", "p"), [s], iters, k, lambda x: pick_v4.ZH_EPS[x])
    raise SystemExit("stage E: threshold not settled after six rounds")

if __name__ == "__main__":
    stages = sys.argv[1:] or ["A", "B", "C", "D"]
    sys.path.insert(0, str(ROOT))
    import pick_v4
    it = None
    if "A" in stages:
        it = stage_a()
    if it is None:
        it = pick_v4.zh_pick_iters()[0]
    if "B" in stages:
        stage_b(it)
    if "C" in stages:
        stage_c(it)
    if "E" in stages:
        stage_e(it)
    if "D" in stages:
        stage_d()
    log("zheng_post: all requested stages done")
