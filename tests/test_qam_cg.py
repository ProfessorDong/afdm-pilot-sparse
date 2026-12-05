"""Tests of 16-QAM, the adjoint path operator and the CG detector."""
import numpy as np

from engine import Config, make_system, draw_channel
from mbtrack import apply_path, apply_path_adj, channel_matrix, lmmse_soft, lmmse_cg, path_ops
from coding import BlockCode, qam16_llr, qam16_bits, qam16_mod, qam16_soft


def test_adjoint_path_operator():
    S = make_system(Config())
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, S.N)) + 1j * rng.standard_normal((1, S.N))
    y = rng.standard_normal((1, S.N)) + 1j * rng.standard_normal((1, S.N))
    for l, k, r in ((3, 1.37, 0.0), (2.4, -0.61, 0.003)):
        lhs = np.vdot(y, apply_path(S, l, k, x, [5], rho=r))
        rhs = np.vdot(apply_path_adj(S, l, k, y, [5], rho=r), x)
        assert np.isclose(lhs, rhs, rtol=1e-10)


def test_cg_matches_direct_lmmse():
    cfg = Config(frac_delay=True)
    S = make_system(cfg)
    ch = draw_channel(cfg, np.random.default_rng(2))
    paths = [(t, k, 0.0) for t, k in zip(ch["tau"], ch["kappa"])]
    b = 3
    H = channel_matrix(S, b, ch["tau"], ch["kappa"], ch["h"])
    rng = np.random.default_rng(3)
    x = np.exp(1j * np.pi / 4 * (2 * rng.integers(0, 4, S.N) + 1))
    s2 = 0.05
    y = H @ x + np.sqrt(s2 / 2) * (rng.standard_normal(S.N) + 1j * rng.standard_normal(S.N))
    idx = np.arange(S.N)
    _, _, _, _, zu, v = lmmse_soft(H, y, None, None, s2, idx)
    Hop, HopH = path_ops(S, b, paths, ch["h"])
    assert np.allclose(Hop(x), H @ x, atol=1e-10)
    _, _, _, _, zc, vc, st = lmmse_cg(Hop, HopH, S.N, y, s2, idx, iters=200)
    mu_d = 1 / (1 + v)                                  # exact per-symbol bias
    mu_c = 1 / (1 + vc[0])
    assert abs(mu_c - np.mean(mu_d)) < 0.02             # averaged bias from E|z|^2
    assert np.mean(np.abs(zc * mu_c - zu * mu_d) ** 2) < 1e-6


def test_16qam_mapping_and_llrs():
    rng = np.random.default_rng(4)
    c = rng.integers(0, 2, 4 * 1000)
    x = qam16_mod(c)
    assert np.isclose(np.mean(np.abs(x) ** 2), 1.0, atol=0.05)
    assert np.array_equal(qam16_bits(x), c)
    # Gray: nearest neighbours differ in one bit
    pts = qam16_mod(np.array([[int(b) for b in f"{i:04b}"] for i in range(16)]).reshape(-1))
    for i in range(16):
        dmin = np.min(np.abs(pts - pts[i])[np.arange(16) != i])
        for j in range(16):
            if j != i and np.isclose(abs(pts[j] - pts[i]), dmin):
                assert bin(i ^ j).count("1") == 1
    # LLR sign equals the transmitted bit at high SNR
    llr = qam16_llr(x, np.full(x.size, 1e-3))
    assert np.array_equal((llr < 0).astype(int), c)
    m, var, hard = qam16_soft(x, np.full(x.size, 1e-4))
    assert np.allclose(m, x, atol=1e-6) and np.allclose(hard, x)


def test_16qam_code_roundtrip():
    C = BlockCode(512, 4)
    assert C.k == 1018 and C.k_payload == 1002
    rng = np.random.default_rng(5)
    u = C.attach_crc(rng.integers(0, 2, C.k_payload))
    x = C.modulate(u)
    v = 10 ** (-12 / 10)                                # 12 dB: rate-1/2 16-QAM decodes
    z = x + np.sqrt(v / 2) * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    uh = C.demod_decode(z, np.full(x.size, v))
    assert np.array_equal(uh, u) and C.check(uh)
    # QPSK codec unchanged
    Cq = BlockCode(512)
    assert Cq.k == 506 and Cq.perm.size == 1024
