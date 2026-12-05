"""Tests of the standard and geometric channel models (gain trajectories, deaths)."""
import numpy as np

from engine import Config, draw_channel, make_system, _block_matrix_exact, _genie_probe_matrix
from channels import CDL, RAY_OFFSETS, cdl_channel


def _probe_equal(cfg, seed, blocks=(0, 5, 15)):
    S = make_system(cfg)
    ch = draw_channel(cfg, np.random.default_rng(seed))
    for b in blocks:
        H = _block_matrix_exact(S, ch, b)
        Hp = _genie_probe_matrix(S, ch, cfg, b)
        assert np.allclose(H, Hp, atol=1e-10), (cfg.channel, b, np.abs(H - Hp).max())
    return ch


def test_cdl_block_matrix_matches_probing():
    for m in ("cdl-c", "cdl-d"):
        ch = _probe_equal(Config(channel=m, frac_delay=True), 11)
        assert np.isclose(np.mean(np.sum(np.abs(ch["gtraj"]) ** 2, 0)), 1.0, rtol=0.6)


def test_cluster_and_hst_block_matrix_matches_probing():
    _probe_equal(Config(channel="cluster", asa_deg=5.0, frac_delay=True), 12)
    _probe_equal(Config(channel="hst", hst_dmin=2.0, frac_delay=True), 13)


def test_death_block_matrix_matches_probing():
    cfg = Config(die_frac=0.5, frac_delay=True)
    ch = _probe_equal(cfg, 14, blocks=(0, 3, 9, 15))
    assert np.sum(np.asarray(ch["died"]) < cfg.B) == 2


def test_cdl_tables_and_powers():
    # 3GPP: CDL-D/E first-tap K-factors 13.3 and 22 dB (LOS ray vs. Laplacian at delay 0)
    assert np.isclose(CDL["D"]["powers"][0] - CDL["D"]["powers"][1], 13.3)
    assert np.isclose(CDL["E"]["powers"][0] - CDL["E"]["powers"][1], 22.0)
    assert np.isclose(np.sqrt(np.mean(RAY_OFFSETS ** 2)), 1.0, atol=0.06)
    # average power of a CDL channel is one (over realizations)
    pw = []
    for s in range(200):
        ch = cdl_channel("C", np.random.default_rng(s), 3.0, 0.15, 64, 512)
        pw.append(np.sum(np.abs(ch["gtraj"][:, 0]) ** 2))
    assert abs(np.mean(pw) - 1.0) < 0.1


def test_cluster_zero_spread_is_specular():
    """c_ASA = 0: every ray of a cluster has the cluster Doppler, so the gain trajectory
    is a single complex exponential."""
    cfg = Config(channel="cluster", asa_deg=0.0, frac_delay=True)
    S = make_system(cfg)
    ch = draw_channel(cfg, np.random.default_rng(3))
    n = np.arange(ch["gtraj"].shape[1])
    for p in range(len(ch["tau"])):
        g = ch["gtraj"][p]
        ref = g[0] * np.exp(1j * 2 * np.pi * ch["kappa"][p] * n / S.N)
        assert np.allclose(g, ref, atol=1e-9)


def test_hst_doppler_follows_geometry():
    cfg = Config(channel="hst", hst_dmin=50.0, frac_delay=True)
    ch = draw_channel(cfg, np.random.default_rng(4))
    g = ch["gtraj"][0]
    # instantaneous Doppler from the phase increments equals kappa(n) at the first sample
    k0 = np.angle(g[1] / g[0]) * 512 / (2 * np.pi)
    assert np.isclose(k0, ch["kappa"][0], atol=1e-6)
    assert np.all(np.abs(ch["kappa"]) <= 3.0 + 1e-12)
