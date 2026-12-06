# Pilot-Sparse Multi-Block AFDM

Reference implementation and artifacts for

> **Pilot-Sparse AFDM with Decision-Directed Doppler Tracking for High-Mobility Links**
> L. Dong, submitted to IEEE Transactions on Vehicular Technology.

An embedded-pilot AFDM block spends a third of its chirps on the pilot and the
null region around it. Consecutive blocks see each path through the same delay
and Doppler, so a path's coefficient advances by a deterministic phase
`exp(j 2 pi kappa b beta)`, `beta = (N + Ncp)/N`, from block to block. One
pilot block initializes the detectable paths; the receiver then predicts,
detects and decodes each block carrying data on all chirps, appends it to a
trusted aperture if its CRC passes, refits the path parameters, and re-acquires
missed paths from the decoded data.

## Status

Every simulation artifact from which the paper and its supplementary material
compute their numbers, figures and tables is in `runs/`. The generators
(`make_*.py`) write their outputs (`numbers*.tex`, `fig_*.tex`, `tab_*.tex`) to a
`paper/` directory, which they create if needed; the manuscript's LaTeX sources
are not part of this repository. `python make_manifest.py` writes
`runs/MANIFEST.json` with the commit, the environment, the SHA-256 and
completed/failed trial counts of every sweep, and the hashes of the generated
outputs.

## Layout

```
mbafdm.py        sample-exact multi-block AFDM transmitter and physical channel
                 (fractional delays, Doppler rate, path births, CFO, shared phase noise)
channels.py      3GPP TR 38.901 CDL models, clustered paths (38.901 ray offsets) and geometric
                 high-speed-train Doppler trajectories (TS 36.104 Annex B.3) as per-path gain
                 trajectories applied exactly by the simulator
engine.py        one simulated frame through every compared receiver on the same channel
mbtrack.py       path operator, LMMSE, variable-projection Gauss-Newton tracker with a
                 trusted (CRC-verified) aperture, data-aided re-acquisition
coding.py        rate-1/2 K=7 convolutional code, CRC-16, soft Viterbi, 16-QAM
run_sweep.py     parallel, resumable sweeps (JSON lines, one line per trial);
                 "seed_by": "snr" pairs every grid point of an SNR on the same channels
aggregate.py     per-point statistics
diagnostics.py   path association, prediction-error diagnostics, paired frame bootstrap
theory_check.py  validation of Approximation 1 (correct cell, retention), Theorem 1
checks.py        numerical checks: Kaufman Jacobian, leakage, ambiguity, guard scaling,
                 RMS delay spread, joint two-path Cramer-Rao benchmark
oracle_guard.py  bound on the saving of an ideal adaptive guard
pick_v2.py       tuned superimposed-pilot configurations (held-out seeds) -> specs/m_main.json
pick_v3.py       held-out choice of the number M of superimposed pilot chirps (rule fixed in
                 its docstring before the M > 1 results were seen)
merge_multipilot.py  merges the rerun of the superimposed receivers into runs/m_main.jsonl
pick_v4.py       held-out choices for the added baselines: first-block superimposed pilot,
                 16-QAM superimposed pilots, Zheng et al. (iterations, eps, M, threshold k) and
                 per-K latency -> runs/pick_v4.json (rules in its docstring)
make_specs_eval.py   evaluation sweep specifications built from the held-out choices
zheng_post.py    held-out re-tuning and re-evaluation of the estimator of Zheng et al. (stages A-D)
diag_grid.py     the estimator of Zheng et al. on its own integer-grid channel model (held-out)
make_numbers.py, make_numbers_v2.py
                 every number quoted in the paper and its supplement -> paper/numbers*.tex
                 (provenance of each number in runs/numbers*.json)
make_figures.py, make_figures_v2.py
                 every generated figure and table -> paper/fig_*.tex, paper/tab_*.tex
make_tables.py   parameter table
replay.py        re-simulates the first trial of every grid point and compares it with the
                 recorded row (runs/REPLAY.json); make_manifest.py writes runs/MANIFEST.json
tests/           unit tests (python -m pytest tests -q)
specs/           sweep definitions
runs/            artifacts
proto/           development gates (not used by the paper)
```

## Reproducing the paper

```bash
pip install -r requirements.txt
python -m pytest tests -q                    # unit tests
python run_sweep.py specs/tune_v2.json       # superimposed-pilot tuning, held-out seeds
python run_sweep.py specs/tune_v3.json       #   grid extension beyond the first boundaries
python run_sweep.py specs/tune_v4.json       #   grid extension (single-block iterations)
python pick_v2.py                            # writes the tuned settings into specs/m_main.json
python run_sweep.py specs/m_main.json        # main comparison: every receiver on the same channels
python run_sweep.py specs/tune_v5.json       # superimposed pilot on M = 2, 4 chirps + tracker, held-out
python run_sweep.py specs/tune_v6.json       #   single-block version, held-out
python pick_v3.py                            # held-out choice of M (runs/tune_v5_choice.json)
python run_sweep.py specs/m_main_mp.json     # superimposed receivers with the chosen M, evaluation seeds
python run_sweep.py specs/m_main_lo.json     # receivers whose random stream shifted (0-6 dB)
python merge_multipilot.py                   # merges both into runs/m_main.jsonl
python run_sweep.py specs/m_cap.json         # order-cap sensitivity (P_max 6, 12), m_main channels
python run_sweep.py specs/m_cap_p8.json      #   P = 8 paths, cap 8 vs 12, m_robust channels
python run_sweep.py specs/m_two.json         # two closely spaced paths
python run_sweep.py specs/m_mismatch.json    # matched-model control (circular channel), filter length
python run_sweep.py specs/m_robust.json      # impairments: paths, Doppler range and rate, births, CFO, phase noise
python run_sweep.py specs/m_frame.json       # frame length B
python run_sweep.py specs/dev_policy.json    # aperture policies, held-out ablations (also
                                             #   dev_policy_two, dev_split, dev_split_two)
python run_sweep.py specs/dev_c2p_ref.json   # paired c2 check (held-out seeds)
python run_sweep.py specs/dev_c2p_irr.json
python theory_check.py && python checks.py && python oracle_guard.py   # all checks (e1-e5, k1-k9) by default
# channel models, 16-QAM and added baselines: these receivers draw their random numbers after
# the receivers above, whose rows are therefore reproduced exactly (replay.py)
python run_sweep.py specs/dev_spf.json       # first-block superimposed pilot, held-out: eps, K
python run_sweep.py specs/dev_spf_ext.json   #   eps grid extension at 4 and 8 dB
python run_sweep.py specs/dev_spf_m.json     #   M = 2, 4 pilot chirps at 4, 8, 12 dB
python run_sweep.py specs/dev_spf_m8.json    #   eps, K again with M = 2 at 8 dB
python run_sweep.py specs/dev_qam_sp.json    # 16-QAM superimposed pilots, held-out (then dev_qam_sp_ext,
                                             #   dev_qam_m, dev_qam_m2, dev_qam_m3: grid extension, M = 2, 4)
python run_sweep.py specs/dev_comb.json      # overhead-matched OFDM comb pilot block, held-out check
python run_sweep.py specs/dev_excl.json      # re-acquisition over the whole aperture, held-out ablation
python run_sweep.py specs/dev_zheng_var.json # Zheng et al.: noise variance in their LMMSE iterations, held-out
python zheng_post.py A B C E                 # Zheng et al., held-out: iterations, (eps, M), threshold k (stepped at its edges)
python pick_v4.py                            # every held-out choice -> runs/pick_v4.json
python run_sweep.py specs/r_main_add.json    # added receivers on the m_main channels (paired)
python run_sweep.py specs/r_main_spf.json    #   first-block pilot at 8 and 10 dB with M = 2
python run_sweep.py specs/r_ss_main.json     #   single-shot baseline, refit kept inside the pilot window
python run_sweep.py specs/r_chan.json        # clustered, 3GPP CDL, high-speed-train geometry, path deaths
python run_sweep.py specs/r_qam.json         # 16-QAM
python run_sweep.py specs/r_qam_nmse.json    #   channel NMSE: its receivers on its first 100 frames per SNR
python run_sweep.py specs/r_nmse.json        # channel NMSE of every estimator, operation counts
python run_sweep.py specs/r_ss_nmse.json     #   single-shot baseline as in r_ss_main
python run_sweep.py specs/r_lat.json         # throughput versus acquisition latency
python run_sweep.py specs/r_cg.json          # matrix-free conjugate-gradient detector
python run_sweep.py specs/r_cx.json          # operation counters, direct detector (decisions equal r_nmse's)
python run_sweep.py specs/r_cx_cg.json       #   CG detector (decisions equal r_cg's)
python run_sweep.py specs/diag_qam_sp.json   # 16-QAM diagnostics, held-out (also diag_qam_nmse)
python run_sweep.py specs/diag_ptrack_sched.json   # re-acquisition schedule of periodic pilots, held-out
python zheng_post.py D                       # Zheng et al. at its choices: grid diagnostics (held-out) and
                                             #   re-runs of its rows of r_main_add and r_nmse (same frames)
python make_numbers.py && python make_numbers_v2.py && python make_figures.py && python make_figures_v2.py
python make_tables.py
python replay.py && python make_manifest.py  # provenance: re-simulation check and manifest
```

The 16 and 20 dB points of `m_main` were recomputed after the tie-breaking rule of
`pick_v2.py` was fixed (ties toward more acquisition blocks); the earlier rows are
kept in `runs/superseded/m_main_points8-9_tiebreak.jsonl`. The superimposed-pilot rows of
`m_main` come from `m_main_mp` and `m_main_lo` (merged by `merge_multipilot.py` into
`runs/superseded/m_main_before_multipilot.jsonl`); the reruns use draw-only receiver tokens
(`rng:conv`, `rng:sp`, `rng:conv-da`) that reproduce the random stream of a full run, and
`replay.py` confirms that a full run of `specs/m_main.json` reproduces the merged rows.

The evaluation specs of these experiments (`specs/r_*.json`) were built by
`make_specs_eval.py` from the held-out choices and are not rebuilt. Rows that were
later recomputed on the same frames are replaced only through `make_figures_v2.RERUNS`,
after the channels are asserted equal: the first-block pilot at 8 and 10 dB
(`r_main_spf`, after its held-out choice moved to M = 2), the single-shot baseline
(`r_ss_main`, `r_ss_nmse`, after its pilot-window refit was confined to the window), and
the estimator of Zheng et al. (`r_main_zheng`, `r_nmse_zheng`). That estimator was first
run with the effective noise variance of its Lemma 2, which counts the data, in every
LMMSE iteration. The held-out check `dev_zheng_var` found the noise variance alone better
after the first iteration, so `zheng_post.py` re-tuned it with that variance
(`Config.zh_noise = "post"`) under rules fixed in `pick_v4.py` before its sweeps ran. The
earlier tuning and diagnostics are kept in `runs/superseded/`, with
`pick_v4_before_zheng_post.json`, the configurations tested by `dev_zheng_var`; no number
in the paper uses the earlier tuning.

Seeds are fixed in the specs; sweeps resume from their JSON-lines files after an
interruption. CPU only; one BLAS thread per worker. The sweeps in `runs/` took about
1,900 CPU-hours (four to five days on 18 cores).

## Verified invariants

- Per-block pilot response equals `exp(j2 pi kappa b beta)` times the block-0
  response to 1e-14 (Lemma 1); the dense and FFT block matrices agree to 1e-15.
- A path lands at chirp index `m0 + alpha - Q*ell`.
- The grating-lobe level of Proposition 2 matches the measured atom correlation to
  four digits for N in {256, 512, 1024} and Ncp in {4,...,64}.

## License

MIT -- see `LICENSE`.
