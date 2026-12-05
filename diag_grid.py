"""Diagnostic on held-out seeds: the estimator of Zheng et al. on its own channel model.

Zheng et al. assume integer delay and Doppler indices. This driver runs run_sweep.py with the
channel draw patched so that every Doppler shift is rounded to the nearest integer; with
frac_delay False in the spec, the delays are integers too. The unpatched twin spec runs the
same seeds on the reference channel (fractional delays and Doppler shifts):

    python diag_grid.py specs/diag_zheng_int_post.json     # patched; the spec must declare the patch
    python run_sweep.py specs/diag_zheng_frac_post.json    # reference channel
(the first pair, diag_zheng_int/frac, ran the configuration evaluated before 2026-12-03; runs/superseded/)

engine.py is not modified, so the code hash recorded by run_sweep.py is that of the unpatched
code; the spec's "patch" field records the change, and every row's true Doppler shifts show it.
"""
import json
import multiprocessing as mp
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy, as in run_sweep.py:
    os.environ.setdefault(_v, "1")                                         # one BLAS thread per worker

import numpy as np  # noqa: E402

import engine  # noqa: E402


def integer_doppler(draw):
    """The channel draw with every Doppler shift rounded to the nearest integer."""
    def f(cfg, rng):
        ch = draw(cfg, rng)
        ch["kappa"] = np.round(np.asarray(ch["kappa"], float))
        return ch
    return f


# patches a spec may declare ("patch" field); replay.py applies the same ones
PATCHES = {"integer_doppler": integer_doppler}


if __name__ == "__main__":
    import run_sweep
    spec = json.load(open(sys.argv[1]))
    assert spec.get("patch") == "integer_doppler", "this driver only runs specs that declare the patch"
    assert spec["base"].get("frac_delay") is False, "the integer grid needs integer delays as well"
    engine._draw_channel = integer_doppler(engine._draw_channel)   # draw_channel() looks the name up at call time
    mp.set_start_method("fork", force=True)                         # the workers inherit the patched module
    run_sweep.main()
