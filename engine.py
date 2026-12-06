"""Simulation engine for pilot-sparse multi-block AFDM (TVT study).

One call to `simulate(cfg, seed)` draws a channel, transmits every waveform
under comparison through the SAME physical channel realization (with
independent data and noise), runs every requested receiver, and returns
per-block symbol errors and GMI. Block energy is N for every block of every
waveform, so all comparisons are at equal transmit power.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.stats import chi2

from mbafdm import MBAFDM
from mbtrack import Tracker, apply_path, channel_matrix, lmmse_soft, lmmse_cg, path_ops, _shift
from coding import BlockCode, qam16_llr, qam16_bits


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
@dataclass
class Config:
    N: int = 512
    Ncp: int = 8
    alpha_max: int = 3
    xi: int = 2
    ell_max: int = 7
    P: int = 4
    kappa_max: float = 3.0          # max |kappa| of any path
    doppler: str = "jakes"          # 'jakes': kappa_max cos(theta), theta~U; 'uniform'
    pdp: str = "exp"                # 'exp': E|h|^2 ~ exp(-tau/tau_rms); 'flat'
    tau_rms: float = 3.0
    frac_delay: bool = False
    rho_max: float = 0.0            # |Doppler rate| bound, kappa units per block
    pn_var: float = 0.0             # Wiener phase-noise increment per sample (rad^2)
    cfo: float = 0.0
    born_frac: float = 0.0          # fraction of paths born mid-frame
    snr_db: float = 15.0
    B: int = 16
    Bp: int = 1
    P_max: int | None = None        # None -> true P (oracle order); int -> CFAR order
    sp_eps: float = 0.2             # superimposed-pilot energy fraction
    sp_iters: int = 3
    window: int | None = None
    model_rho: bool = False
    reacq_every: int = 0            # tracker data-aided re-acquisition period (blocks)
    reacq_sched_data: bool = False  # count data blocks only for that period (held-out check of periodic pilots)
    c2: float | None = None         # second chirp parameter; None -> 1/(2N)
    sp_acq_blocks: int = 1          # superimposed pilot + tracker: blocks used for acquisition
    spt_eps: float | None = None    # superimposed pilot + tracker: pilot fraction (None -> sp_eps)
    spl_eps: float = 0.15           # low-latency variant 'sp-track-ll' (acquisition from spl_K blocks)
    spl_K: int = 4
    # number of equally spaced superimposed pilot chirps sharing the pilot energy eps*N
    # (Zheng et al., TVT 2025, use several); 1 = the single pilot chirp at m0
    sp_M: int = 1                   # single-block iterative version 'sp'
    spt_M: int = 1                  # superimposed pilot + tracker ('sp-track', 'sp-trackK')
    spl_M: int = 1                  # low-latency variant 'sp-track-ll'
    aperture_res: bool = True       # Doppler resolution thresholds shrink with the aperture
    reacq_level: str = "residual"   # re-acquisition CFAR level: 'noise' or 'residual'
    receivers: tuple = ("genie", "conv", "sp", "openloop", "track")
    ofdm: bool = False              # include OFDM same-architecture baseline
    coded: bool = False             # rate-1/2 K=7 conv. code per block
    decision: str = "soft"          # tracker regression symbols: soft | hard | decoded
    taps: int = 24                  # fractional-delay filter: Kaiser-windowed sinc of 2*taps+1 taps
    circular: bool = False          # matched-model control: receiver's circular delay model, no IBI
    diag: bool = False              # record tracker diagnostics (prediction error, CRC, insertions)
    tp_dk: float | None = None      # two-path study: Doppler separation (subcarrier spacings)
    tp_dl: float = 0.0              # two-path study: delay separation (samples)
    trk_policy: str = "keep"        # failed-block model policy (mbtrack.Tracker.policy)
    trk_split: bool = False         # local split test (ablation)
    # ---- channel models, added receivers, 16-QAM (defaults leave sweeps that do not set them unchanged) ----
    channel: str = "spec"           # 'spec' (reference) | 'cluster' | 'cdl-a'..'cdl-e' | 'hst'
    asa_deg: float = 0.0            # 'cluster': cluster angular spread c_ASA (degrees)
    ds_ns: float = 300.0            # 'cdl-*': delay spread (ns)
    fs_hz: float = 512e3            # sample rate of the physical mapping (HSR: N * 1 kHz)
    hst_dmin: float = 50.0          # 'hst': lateral distance of the radio head (m)
    hst_dmult: float = 10.0         # 'hst': scatterers at lateral distance U[dmin, dmult * dmin]
    hst_ds: float = 1000.0          # 'hst': along-track offsets within +-ds/2 (m)
    v_mps: float = 152.5            # 'hst': train speed (m/s); kappa_max = 3 at 5.9 GHz, 1 kHz
    die_frac: float = 0.0           # fraction of paths that vanish mid-frame
    mod: str = "qpsk"               # 'qpsk' | '16qam' (coded frames)
    spf_eps: float = 0.3            # first-block superimposed pilot: pilot fraction of its blocks
    spf_K: int = 1                  #   number of superimposed-pilot blocks (= acquisition blocks)
    spf_M: int = 1                  #   pilot chirps per superimposed block
    det: str = "direct"             # 'direct' (exact LMMSE) | 'cg' (matrix-free conjugate gradients)
    cg_iters: int = 16
    excl: str = "window"            # re-acquisition exclusion radius: 'window' | 'aperture'
    nmse: bool = False              # record per-block channel NMSE of every receiver
    ss_box: bool = False            # single-shot 'conv': keep its pilot-window refit inside the region the window
                                    #   observes (delays [0, ell_max], Doppler on the acquisition grid); False
                                    #   reproduces the runs made before 2026-11-30 (m_main, r_nmse)
    zh_k: float = 3.0               # Zheng et al. threshold coefficient
    zh_iters: int = 3               # Zheng et al. iterations
    zh_M: int = 1                   # Zheng et al. pilot chirps
    zh_eps: float = 0.2             # Zheng et al. pilot fraction
    zh_noise: str = "lemma2"        # Zheng et al. LMMSE noise after the first iteration: "lemma2" (their eq. (29): the
                                    # covariance of Lemma 2, data still counted) or "post" (noise only: the detected data are
                                    # cancelled, as their eq. (21) assumes; the evaluated configuration, see pick_v4.ZH_NOISE)
    zh_prior: str = "lmmse"         # Zheng et al. gain prior: "lmmse" (C_h = I/|grid|, evaluated) or "ls" (no prior, their App. C)


def make_system(cfg: Config) -> MBAFDM:
    return MBAFDM(N=cfg.N, Ncp=cfg.Ncp, alpha_max=cfg.alpha_max, xi=cfg.xi, ell_max=cfg.ell_max, c2=cfg.c2)


def ofdm_comb_system(cfg: Config) -> MBAFDM:
    """OFDM (c1 = c2 = 0) pilot block with a guarded comb: ell_max + 1 equally spaced pilot
    tones (spacing N/(ell_max+1), so delays 0..ell_max are unambiguous across tones), each
    with a response region of +-(alpha_max + xi) tones (Doppler spreading) and a data-free
    margin of the same width, so that no data tone leaks into a response region through any
    admissible Doppler shift -- the frequency-domain counterpart of the AFDM guard design.
    The pilot energy equals the reserved region's (as for the AFDM pilot)."""
    So = ofdm_system(cfg)
    a = So.alpha_max + So.xi
    L = So.ell_max + 1
    assert So.N % L == 0
    tones = (So.m0 + np.arange(L) * (So.N // L)) % So.N
    So.comb = tones
    So.W = np.concatenate([(k + np.arange(-a, a + 1)) % So.N for k in tones])
    So.zero_set = np.unique(np.concatenate([(k + np.arange(-2 * a, 2 * a + 1)) % So.N for k in tones]))
    assert len(So.zero_set) == L * (4 * a + 1)
    mask = np.ones(So.N, bool); mask[So.zero_set] = False
    So.data_idx = np.flatnonzero(mask)
    So.Ep = float(len(So.zero_set))
    pv = np.zeros(So.N, complex)
    pv[tones] = np.sqrt(So.Ep / L)
    So.pilot_vec = pv
    return So


def ofdm_system(cfg: Config) -> MBAFDM:
    S = make_system(cfg)
    S.c1, S.c2 = 0.0, 0.0
    n = np.arange(S.N)
    S.dc1 = np.ones(S.N, complex)
    S.dc2 = np.ones(S.N, complex)
    return S


def draw_channel(cfg: Config, rng):
    ch = _draw_channel(cfg, rng)
    if cfg.die_frac > 0:
        # a fraction of the paths alive at the start vanishes at a block drawn uniformly
        # from Bp + 1 to B - 1 (never a path that is born during the frame)
        P = len(ch["tau"])
        alive = np.flatnonzero(np.asarray(ch["born"]) == 0)
        nd = int(round(cfg.die_frac * P))
        died = np.full(P, cfg.B, int)
        died[rng.choice(alive, min(nd, alive.size), replace=False)] = rng.integers(cfg.Bp + 1, cfg.B, min(nd, alive.size))
        ch["died"] = died
    return ch


def _draw_channel(cfg: Config, rng):
    if cfg.channel.startswith("cdl-"):
        from channels import cdl_channel
        return cdl_channel(cfg.channel[4:].upper(), rng, cfg.kappa_max, cfg.ds_ns * 1e-9 * cfg.fs_hz,
                           cfg.B * (cfg.N + cfg.Ncp), cfg.N)
    if cfg.channel in ("cluster", "hst"):
        # the reference draw (delays, arrival angle, power profile, Rayleigh gains), then
        # each path becomes a cluster of rays or follows a geometric Doppler trajectory
        from channels import cluster_channel, hst_channel
        P, L = cfg.P, cfg.B * (cfg.N + cfg.Ncp)
        tau = np.sort(rng.uniform(0, cfg.ell_max - 0.5, P)) if cfg.frac_delay else \
            rng.choice(cfg.ell_max + 1, P, replace=False).astype(float)
        theta = rng.uniform(0, 2 * np.pi, P)
        pw = np.exp(-tau / cfg.tau_rms) if cfg.pdp == "exp" else np.ones(P)
        pw = pw / pw.sum()
        h = np.sqrt(pw / 2) * (rng.standard_normal(P) + 1j * rng.standard_normal(P))
        if cfg.channel == "cluster":
            return cluster_channel(tau, theta, pw, cfg.asa_deg, rng, cfg.kappa_max, L, cfg.N)
        dist = np.concatenate([[cfg.hst_dmin], rng.uniform(cfg.hst_dmin, cfg.hst_dmult * cfg.hst_dmin, P - 1)])
        x0 = rng.uniform(-cfg.hst_ds / 2, cfg.hst_ds / 2, P)
        return hst_channel(tau, h, dist, x0, cfg.kappa_max, cfg.v_mps / cfg.fs_hz, L, cfg.N)
    if cfg.tp_dk is not None:
        # two equal-power paths separated by (tp_dl, tp_dk), random placement and phases
        c = rng.uniform(-cfg.kappa_max + cfg.tp_dk / 2, cfg.kappa_max - cfg.tp_dk / 2)
        kap = np.array([c - cfg.tp_dk / 2, c + cfg.tp_dk / 2])
        t1 = rng.uniform(0, cfg.ell_max - 0.5 - cfg.tp_dl) if cfg.frac_delay else \
            float(rng.integers(0, cfg.ell_max + 1 - int(cfg.tp_dl)))
        tau = np.array([t1, t1 + cfg.tp_dl])
        h = np.sqrt(0.25) * (rng.standard_normal(2) + 1j * rng.standard_normal(2))
        return dict(tau=tau, kappa=kap, h=h, rho=np.zeros(2), born=np.zeros(2, int))
    P = cfg.P
    if cfg.frac_delay:
        tau = np.sort(rng.uniform(0, cfg.ell_max - 0.5, P))
    else:
        tau = rng.choice(cfg.ell_max + 1, P, replace=False).astype(float)
    if cfg.doppler == "jakes":
        kap = cfg.kappa_max * np.cos(rng.uniform(0, 2 * np.pi, P))
    else:
        kap = rng.uniform(-cfg.kappa_max, cfg.kappa_max, P)
    pw = np.exp(-tau / cfg.tau_rms) if cfg.pdp == "exp" else np.ones(P)
    pw = pw / pw.sum()
    h = np.sqrt(pw / 2) * (rng.standard_normal(P) + 1j * rng.standard_normal(P))
    rho = rng.uniform(-cfg.rho_max, cfg.rho_max, P) if cfg.rho_max > 0 else np.zeros(P)
    born = np.zeros(P, int)
    if cfg.born_frac > 0:
        nb = int(round(cfg.born_frac * P))
        born[rng.choice(P, nb, replace=False)] = rng.integers(cfg.Bp + 1, cfg.B, nb)
    return dict(tau=tau, kappa=kap, h=h, rho=rho, born=born)


class Payload:
    """Builds data symbols (coded or uncoded) for a block and remembers the bits."""

    def __init__(self, coded, rng, bps=2):
        self.coded, self.rng, self.bps = coded, rng, bps
        self.bits = {}

    def symbols(self, key, n):
        if not self.coded:
            assert self.bps == 2, "uncoded frames are QPSK"
            return MBAFDM.qpsk(self.rng, n)
        C = BlockCode(n, self.bps)
        u = C.attach_crc(self.rng.integers(0, 2, C.k_payload))
        self.bits[key] = u
        return C.modulate(u)


def build_frame(S, kinds, pay, tag):
    x = np.zeros((len(kinds), S.N), complex)
    for b, k in enumerate(kinds):
        if k == "P":
            x[b, S.data_idx] = pay.symbols((tag, b), S.data_idx.size)
            x[b, S.m0] = np.sqrt(S.Ep)
        else:
            x[b] = pay.symbols((tag, b), S.N)
    return x


def make_codec(bps=2):
    """Decoder-aided decisions with CRC gating: a block whose CRC passes feeds
    back re-encoded symbols; a failed block feeds back None (the tracker then
    uses its soft symbols and flags the block)."""
    def codec(kind, zu, v):
        C = BlockCode(zu.size, bps)
        u = C.demod_decode(zu, v)
        return u, (C.modulate(u) if C.check(u) else None)
    return codec


def awgn(rng, shape, sigma2):
    return np.sqrt(sigma2 / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def gmi_qpsk(zu, v, x):
    """Empirical BICM GMI (bits) per symbol for unit-energy QPSK with the
    receiver's own Gaussian metric (mismatched decoding)."""
    llr_r = 2 * np.sqrt(2) * zu.real / v
    llr_i = 2 * np.sqrt(2) * zu.imag / v
    sr = np.sign(x.real); si = np.sign(x.imag)
    t = np.logaddexp(0, -sr * llr_r) + np.logaddexp(0, -si * llr_i)
    return 2.0 - np.sum(t) / np.log(2) / x.size


def gmi_16qam(zu, v, x):
    """Empirical BICM GMI (bits) per symbol for unit-energy 16-QAM, exact bit metrics."""
    llr = qam16_llr(zu, v)
    s = 1 - 2 * qam16_bits(x)
    return 4.0 - np.sum(np.logaddexp(0, -s * llr)) / np.log(2) / x.size


def score(xh, zu, v, x, idx, mod="qpsk"):
    err = int(np.sum(np.abs(xh - x[idx]) > 1e-6))
    g = max((gmi_16qam if mod == "16qam" else gmi_qpsk)(zu, v, x[idx]), 0.0)
    return err, g * idx.size, idx.size


# ----------------------------------------------------------------------------
# estimators shared by receivers
# ----------------------------------------------------------------------------
class Acquirer:
    """Chirp-domain multi-block acquisition on the pilot window W (AFDM)."""

    def __init__(self, S: MBAFDM, kstep=0.02, kpad=0.6):
        self.S = S
        self.L = S.ell_max + 1
        self.KG = np.arange(-S.alpha_max - kpad, S.alpha_max + kpad + 1e-9, kstep)
        A = S.atoms(range(self.L), self.KG)
        self.An = A / np.linalg.norm(A, axis=-1, keepdims=True)
        self.kstep = kstep
        # guard chirps outside W: noise (+ tiny leakage) only -> noise estimate
        self.G = np.setdiff1d(S.zero_set, S.W)
        self.G = self.G[self.G != S.m0]
        self.Wsel = S.W                        # chirps on which the pilot response is read

    def atom(self, l, k):
        return self.S.atoms([l], [k])[0, 0]

    def ph(self, k, B):
        return np.exp(1j * 2 * np.pi * k * np.arange(B) * self.S.beta)

    def design(self, paths, B):
        return np.stack([np.outer(self.ph(k, B), self.atom(l, k)).reshape(-1) for l, k in paths], 1)

    def ls(self, y, paths):
        D = self.design(paths, y.shape[0])
        g, *_ = np.linalg.lstsq(D, y.reshape(-1), rcond=None)
        return g, (y.reshape(-1) - D @ g).reshape(y.shape)

    def s_nc(self, r, l, k):
        a = self.atom(l, k)
        return np.sum(np.abs(r @ np.conj(a)) ** 2) / np.vdot(a, a).real

    def s_coh(self, r, l, k):
        a = self.atom(l, k)
        return np.abs(np.conj(self.ph(k, r.shape[0])) @ (r @ np.conj(a))) ** 2 / np.vdot(a, a).real

    @staticmethod
    def _max1d(f, lo, hi, n):
        from scipy.optimize import minimize_scalar
        kk = np.linspace(lo, hi, n)
        v = [f(k) for k in kk]
        i = int(np.argmax(v))
        h = (hi - lo) / (n - 1)
        return minimize_scalar(lambda k: -f(k), bounds=(kk[i] - h, kk[i] + h), method="bounded",
                               options={"xatol": 1e-7}).x

    def fit_kappa(self, r, l, k0):
        B = r.shape[0]
        kc = self._max1d(lambda k: self.s_nc(r, l, k), k0 - self.kstep, k0 + self.kstep, 5)
        if B == 1:
            return kc
        half = 0.5 / self.S.beta
        n = int(np.ceil(2 * half * B * self.S.beta * 8)) + 1
        return self._max1d(lambda k: self.s_coh(r, l, k), kc - half, kc + half, n)

    def noise_var(self, Yfull):
        return float(np.mean(np.abs(Yfull[:, self.G]) ** 2))

    def run(self, Yfull, P_max, P_known=None, pfa=1e-3, sweeps=2, sigma2=None):
        """Greedy extraction; order = P_known if given, else CFAR on the
        non-coherent map with the guard-based noise estimate."""
        y = Yfull[:, self.Wsel]
        B = y.shape[0]
        s2 = self.noise_var(Yfull) if sigma2 is None else sigma2
        cells = self.L * len(self.KG)
        thr = s2 * chi2.isf(pfa / cells, 2 * B) / 2
        paths = []
        r = y.copy()
        cap = P_known if P_known is not None else P_max
        for _ in range(cap):
            C = np.einsum("lkw,bw->lkb", np.conj(self.An), r)
            s = np.sum(np.abs(C) ** 2, -1)
            l, i = np.unravel_index(np.argmax(s), s.shape)
            if P_known is None and s[l, i] < thr and paths:
                break                              # (the strongest candidate is always kept)
            k = self.fit_kappa(r, l, self.KG[i])
            paths.append((int(l), float(k)))
            _, r = self.ls(y, paths)
        if not paths:
            return [], np.zeros(0, complex)
        for _ in range(sweeps):
            for p in range(len(paths)):
                others = paths[:p] + paths[p + 1:]
                rp = self.ls(y, others)[1] if others else y
                l = paths[p][0]
                paths[p] = (l, float(self.fit_kappa(rp, l, paths[p][1])))
        g, _ = self.ls(y, paths)
        return paths, g / np.sqrt(self.S.Ep)



def sp_pilot(S: MBAFDM, eps, M=1):
    """Superimposed pilot of total energy eps*N on M equally spaced chirps m0 + jN/M.
    The pilot windows W + jN/M must be disjoint, so N/M >= |W|."""
    assert S.N % M == 0 and S.N // M >= len(S.W), "pilot windows would overlap"
    pos = (S.m0 + np.arange(M) * (S.N // M)) % S.N
    x = np.zeros(S.N, complex)
    x[pos] = np.sqrt(eps * S.N / M)
    return x


class MultiPilotAcquirer(Acquirer):
    """Acquisition for a superimposed pilot on M > 1 equally spaced chirps: the atoms are
    the responses to the unit-norm pilot pattern read on the union of the M pilot
    windows, and the interference-plus-noise level is measured on all other chirps."""

    def __init__(self, S: MBAFDM, M, kstep=0.02, kpad=0.6):
        self.S = S
        self.M = M
        self.L = S.ell_max + 1
        self.KG = np.arange(-S.alpha_max - kpad, S.alpha_max + kpad + 1e-9, kstep)
        self.kstep = kstep
        self.p = sp_pilot(S, 1.0 / S.N, M)                     # unit-norm pattern
        self.Wsel = np.concatenate([(S.W + j * (S.N // M)) % S.N for j in range(M)])
        assert len(np.unique(self.Wsel)) == len(self.Wsel)
        mask = np.ones(S.N, bool)
        mask[self.Wsel] = False
        self.G = np.flatnonzero(mask)
        A = self._atoms(range(self.L), self.KG)
        self.An = A / np.linalg.norm(A, axis=-1, keepdims=True)

    def _atoms(self, ells, kappas):
        S = self.S
        s = S.idaft(self.p)
        n_abs = np.arange(S.Ncp, S.Ncp + S.N)
        kappas = np.atleast_1d(kappas)
        out = np.empty((len(ells), len(kappas), len(self.Wsel)), complex)
        for i, l in enumerate(ells):
            ph = np.exp(1j * 2 * np.pi * np.outer(kappas, n_abs) / S.N)
            out[i] = S.daft(np.roll(s, int(l))[None, :] * ph)[:, self.Wsel]
        return out

    def atom(self, l, k):
        return self._atoms([l], [k])[0, 0]


class CombAcquirer(MultiPilotAcquirer):
    """Acquisition from the comb pilot of ofdm_comb_system: atoms are the responses of the
    unit-norm comb on the union of the response regions; the noise level is measured on the
    reserved tones outside them (data-free)."""

    def __init__(self, So, kstep=0.02, kpad=0.6):
        self.S = So
        self.M = len(So.comb)
        self.L = So.ell_max + 1
        self.KG = np.arange(-So.alpha_max - kpad, So.alpha_max + kpad + 1e-9, kstep)
        self.kstep = kstep
        self.p = So.pilot_vec / np.sqrt(So.Ep)
        self.Wsel = So.W
        self.G = np.setdiff1d(So.zero_set, So.W)
        A = self._atoms(range(self.L), self.KG)
        self.An = A / np.linalg.norm(A, axis=-1, keepdims=True)


_MPA = {}


def sp_acquirer(S: MBAFDM, acq: Acquirer, M):
    """The single-pilot acquirer for M = 1 (unchanged); a cached multi-pilot one otherwise."""
    if M == 1:
        return acq
    key = (S.N, S.Ncp, S.alpha_max, S.xi, S.ell_max, S.m0, M)
    if key not in _MPA:
        _MPA[key] = MultiPilotAcquirer(S, M)
    acq_m = _MPA[key]
    acq_m.S = S              # the cached atoms depend only on the design; S.Ep etc. are this trial's
    return acq_m


def known_block_acquire(S: MBAFDM, Y, X, blocks, P, kmax, kstep=0.02, sigma2=None, pfa=1e-3):
    """Waveform-agnostic acquisition from fully known blocks (OFDM training):
    greedy matched filter over (integer delay, Doppler) with LS refits, stopped
    by a CFAR test against the noise level (the strongest path is always kept)."""
    KG = np.arange(-kmax - 0.6, kmax + 0.6 + 1e-9, kstep)
    y = Y.reshape(-1)
    paths = []
    r = y.copy()
    for _ in range(P):
        best = (-1, None)
        for l in range(S.ell_max + 1):
            # vectorised over Doppler: correlate r with the block responses
            sc = []
            for k in KG:
                c = apply_path(S, l, k, X, blocks).reshape(-1)
                sc.append(np.abs(np.vdot(c, r)) ** 2 / np.vdot(c, c).real)
            i = int(np.argmax(sc))
            if sc[i] > best[0]:
                best = (sc[i], (l, KG[i]))
        cells = (S.ell_max + 1) * len(KG) * kstep          # ~independent cells (1-bin resolution)
        if sigma2 is not None and paths and best[0] < sigma2 * -np.log(pfa / cells):
            break
        paths.append((int(best[1][0]), float(best[1][1])))
        D = np.stack([apply_path(S, l, k, X, blocks).reshape(-1) for l, k in paths], 1)
        g, *_ = np.linalg.lstsq(D, y, rcond=None)
        r = y - D @ g
    return paths


# ----------------------------------------------------------------------------
# receivers
# ----------------------------------------------------------------------------
def detect_frame(S, Y, kinds, est_of_block, sigma2, xknown=None, mod="qpsk"):
    """LMMSE-detect each block with the channel est_of_block(b) -> (ells, kaps, h)."""
    pil = np.zeros(S.N, bool); pil[S.zero_set] = True
    xp = np.zeros(S.N, complex); xp[S.m0] = np.sqrt(S.Ep)
    out = []
    for b, k in enumerate(kinds):
        ells, kaps, h = est_of_block(b)
        H = channel_matrix(S, b, ells, kaps, h)
        if k == "T":
            out.append(None); continue
        if k == "P":
            idx = S.data_idx
            hd, _, _, _, zu, v = lmmse_soft(H, Y[b], pil, xp, sigma2, idx, mod=mod)
        else:
            idx = np.arange(S.N)
            hd, _, _, _, zu, v = lmmse_soft(H, Y[b], None, None, sigma2, idx, mod=mod)
        out.append((hd, zu, v, idx))
    return out


def simulate(cfg: Config, seed: int):
    rng = np.random.default_rng(seed)
    S = make_system(cfg)
    sigma2 = 10 ** (-cfg.snr_db / 10)
    ch = draw_channel(cfg, rng)
    B, Bp = cfg.B, cfg.Bp
    Tb = S.N + S.Ncp
    # one oscillator realization shared by every waveform of this trial (paired comparison)
    pn = None
    if cfg.pn_var > 0:
        rpn = np.random.default_rng([seed, 7])
        pn = np.cumsum(np.sqrt(cfg.pn_var) * rpn.standard_normal(B * Tb))

    def rx(Sx, xx):
        """Noise-free received frame (B, N) of transmitted chirp-domain symbols xx."""
        if cfg.circular:
            # matched-model control: each block passes through the receiver's own
            # circular band-limited delay model; no inter-block interference
            assert "gtraj" not in ch and "died" not in ch
            Yn = np.zeros((B, Sx.N), complex)
            for p in range(len(ch["tau"])):
                Yn += ch["h"][p] * apply_path(Sx, ch["tau"][p], ch["kappa"][p], xx, np.arange(B), rho=ch["rho"][p])
            return Yn
        st = Sx.channel(Sx.transmit(xx), ch["tau"], ch["kappa"], ch["h"], rho=ch["rho"], born=ch["born"],
                        cfo=cfg.cfo, taps=cfg.taps, pn_traj=pn, died=ch.get("died"), gtraj=ch.get("gtraj"))
        return Sx.receive(st, B)

    Htrue = {}

    def H_true(b, with_pn=True):
        """Block b's exact DAFT-domain matrix (deterministic channel, and the shared
        phase-noise trajectory if with_pn)."""
        key = (b, with_pn)
        if key not in Htrue:
            if cfg.circular:
                Htrue[key] = channel_matrix(S, b, ch["tau"], ch["kappa"], ch["h"], ch["rho"])
            else:
                Htrue[key] = _block_matrix_exact(S, ch, b, cfo=cfg.cfo, taps=cfg.taps,
                                                 pn=(pn[b * Tb + S.Ncp:(b + 1) * Tb] if (with_pn and pn is not None) else None))
        return Htrue[key]

    res = {"seed": seed}
    timing = {}

    def tally(name, dets, x, t0, tag="A"):
        e, g, n, bl, ib = [], [], [], [], []
        for b, d in enumerate(dets):
            if d is None:
                e.append(0); g.append(0.0); n.append(0); bl.append(0); ib.append(0); continue
            hd, zu, v, idx = d[:4]
            eb, gb, nb = score(hd, zu, v, x[b], idx, cfg.mod)
            e.append(eb); g.append(gb); n.append(nb)
            if cfg.coded:
                u = pay.bits[(tag, b)]
                uh = d[4] if len(d) > 4 else BlockCode(idx.size, bps).demod_decode(zu, v)
                ok = bool(np.array_equal(uh, u))
                bl.append(0 if ok else 1); ib.append(u.size - 16 if ok else 0)
        res[name] = {"err": e, "gmi": g, "n": n}
        if cfg.coded:
            res[name].update({"blerr": bl, "goodbits": ib})
        timing[name] = time.time() - t0

    def diag(T, x, Yn=None):
        """Tracker diagnostics: prediction-error-to-noise ratio of every predicted
        block (channel used to first detect it vs the true block matrix, applied to
        the transmitted block), CRC/trust status, insertions, merges, path sets."""
        rho = []
        for b in sorted(T.pred):
            pth, hh = T.pred[b]
            Hp = channel_matrix(S, b, [p[0] for p in pth], [p[1] for p in pth], hh, [p[2] for p in pth]) \
                if len(pth) else np.zeros((S.N, S.N), complex)
            e = (Hp - H_true(b)) @ x[b]
            rho.append(float(np.vdot(e, e).real / (S.N * sigma2)))
        out = {"rho_pred": rho, "crc": T.crc_ok.astype(int).tolist(), "trusted": T.trusted.astype(int).tolist(),
               "n_insert": T.n_insert, "n_merge": T.n_merge, "n_split": T.n_split, "n_rollback": T.n_rollback,
               "degraded": T.degraded.astype(int).tolist(),
               "traj_k": [list(map(float, k)) for _, k, _ in T.traj_log] if hasattr(T, "traj_log") else None,
               "final": [(p[0], p[1], float(abs(g))) for p, g in zip(T.final[0], T.final[1])]}
        if Yn is not None:              # residual inter-block interference + delay-model mismatch
            ibi = [float(np.vdot(Yn[b] - H_true(b) @ x[b], Yn[b] - H_true(b) @ x[b]).real /
                         np.vdot(H_true(b) @ x[b], H_true(b) @ x[b]).real) for b in range(B)]
            out["ibi"] = float(np.mean(ibi))
            if "gtraj" not in ch:
                Hc = channel_matrix(S, 0, ch["tau"], ch["kappa"], ch["h"], ch["rho"])
                out["circ_mismatch"] = float(np.linalg.norm(H_true(0, False) - Hc) ** 2 / np.linalg.norm(H_true(0, False)) ** 2)
        return out

    kinds = "P" * Bp + "D" * (B - Bp)
    bps = 4 if cfg.mod == "16qam" else 2
    pay = Payload(cfg.coded, rng, bps)
    x = build_frame(S, kinds, pay, "A")
    Yn = rx(S, x)
    Y = Yn + awgn(rng, Yn.shape, sigma2)
    acq = Acquirer(S)
    P_known = cfg.P if cfg.P_max is None else None
    P_cap = cfg.P if cfg.P_max is None else cfg.P_max
    codec_da = make_codec(bps) if cfg.coded else None
    def mkT(trust="strict", keep_kinds="P"):
        return Tracker(S, soft=True, window=cfg.window, redetect=True, est_delay=cfg.frac_delay,
                       model_rho=cfg.model_rho, reacq_every=cfg.reacq_every, kmax=cfg.kappa_max + 0.5,
                       P_cap=P_cap, aperture_res=cfg.aperture_res, reacq_level=cfg.reacq_level, trust=trust,
                       policy=cfg.trk_policy, split=cfg.trk_split, mod=cfg.mod, det=cfg.det,
                       cg_iters=cfg.cg_iters, excl=cfg.excl, keep_kinds=keep_kinds,
                       sched_data=cfg.reacq_sched_data)

    def genie_dets(Yx, knd, with_pn=True, sp=None, cg=False):
        """Perfect CSI (true current-block matrices). sp = (eps, M) for superimposed-pilot
        blocks 'S' (known pilot removed, data scaled by sqrt(1 - eps)); cg: conjugate-gradient
        detector with averaged variances instead of the exact LMMSE."""
        pil = np.zeros(S.N, bool); pil[S.zero_set] = True
        xp = np.zeros(S.N, complex); xp[S.m0] = np.sqrt(S.Ep)
        out = []
        for b, k in enumerate(knd):
            H = H_true(b, with_pn)
            if k == "S":
                eps, M = sp
                xsp = sp_pilot(S, eps, M)
                r, Hd, idx, kn = Yx[b] - H @ xsp, H * np.sqrt(1 - eps), np.arange(S.N), None
            elif k == "P":
                r, Hd, idx, kn = Yx[b], H, S.data_idx, (pil, xp)
            else:
                r, Hd, idx, kn = Yx[b], H, np.arange(S.N), None
            if cg:
                hd, _, _, _, zu, v, _ = lmmse_cg(lambda u: Hd @ u, lambda u: Hd.conj().T @ u, S.N, r, sigma2, idx,
                                                 x_known=(xp if kn is not None else None), iters=cfg.cg_iters, mod=cfg.mod)
            elif kn is not None:
                hd, _, _, _, zu, v = lmmse_soft(Hd, r, kn[0], kn[1], sigma2, idx, mod=cfg.mod)
            else:
                hd, _, _, _, zu, v = lmmse_soft(Hd, r, None, None, sigma2, idx, mod=cfg.mod)
            out.append((hd, zu, v, idx))
        return out

    Ttrue = {}

    def nmse_of(models):
        """Per-block NMSE of a parametric estimate {b: (paths, h, b_time)} of the true
        current-block map (time domain, i.e. the DAFT-domain matrix up to unitary maps)."""
        I = np.eye(S.N)
        out = []
        for b in range(B):
            if b not in models or models[b] is None:
                out.append(None); continue
            pth, hh, bt = models[b]
            if b not in Ttrue:
                Ttrue[b] = _block_matrix_exact(S, ch, b, cfo=cfg.cfo, taps=cfg.taps, time_domain=True,
                                               pn=(pn[b * Tb + S.Ncp:(b + 1) * Tb] if pn is not None else None))
            t = bt * Tb + S.Ncp + np.arange(S.N)
            G = np.zeros((S.N, S.N), complex)
            for p, g in zip(pth, hh):
                r = p[2] if len(p) > 2 else 0.0
                ph = g * np.exp(1j * 2 * np.pi * (p[1] * t + 0.5 * r * t * t / Tb) / S.N)
                G += ph[:, None] * _shift(S, I.T, p[0]).T
            out.append(float(np.linalg.norm(G - Ttrue[b]) ** 2 / np.linalg.norm(Ttrue[b]) ** 2))
        return out

    def record(name, T=None, models=None):
        """Optional per-receiver records: NMSE of the final channel of every block and
        the tracker's operation counts."""
        if cfg.nmse:
            if models is None and T is not None:
                models = {b: (m[0], m[1], b) for b, m in T.final_model.items()}
            if models is not None:
                res["nmse-" + name] = nmse_of(models)
        if T is not None and (cfg.nmse or cfg.det == "cg" or cfg.diag):
            res["cnt-" + name] = dict(T.cnt)

    if "genie" in cfg.receivers:
        t0 = time.time()
        tally("genie", genie_dets(Y, kinds), x, t0)
    if "genie-det" in cfg.receivers:                 # knows the channel but not the oscillator phase
        t0 = time.time()
        tally("genie-det", genie_dets(Y, kinds, with_pn=False), x, t0)
    if "genie-cg" in cfg.receivers:                  # perfect CSI, matrix-free CG detector
        t0 = time.time()
        tally("genie-cg", genie_dets(Y, kinds, cg=True), x, t0)

    if "conv" in cfg.receivers:
        # per-block embedded pilot, single-shot pilot-window estimate (no data-aided iterations)
        t0 = time.time()
        xc = build_frame(S, "P" * B, pay, "C")
        Yc = rx(S, xc) + awgn(rng, (B, S.N), sigma2)
        ests = []
        Tpol = Tracker(S, est_delay=True)
        xpil = np.zeros((1, S.N), complex); xpil[0, S.m0] = np.sqrt(S.Ep)
        for b in range(B):
            paths, h = acq.run(Yc[b:b + 1], P_cap, P_known, sigma2=sigma2)
            if cfg.frac_delay and paths:
                box = ((0.0, float(S.ell_max)), (float(acq.KG[0]), float(acq.KG[-1]))) if cfg.ss_box else None
                pr, g, _ = Tpol.refit(Yc[b:b + 1], xpil, [b], paths, rows=S.W, box=box)
                ests.append(([p[0] for p in pr], [p[1] for p in pr], g))
                continue
            kk = np.array([p[1] for p in paths])
            ests.append(([p[0] for p in paths], kk, h * np.exp(-1j * 2 * np.pi * kk * b * S.beta)))
        tally("conv", detect_frame(S, Yc, "P" * B, lambda b: ests[b], sigma2, mod=cfg.mod), xc, t0, "C")
        record("conv", models={b: ([(l, k, 0.0) for l, k in zip(e[0], e[1])], e[2], b) for b, e in enumerate(ests)})
    elif "rng:conv" in cfg.receivers:
        # draw-only token: the random draws of the skipped frame (payload, noise), so that
        # a rerun of a subset of receivers sees exactly the random stream of the full run
        build_frame(S, "P" * B, pay, "C"); awgn(rng, (B, S.N), sigma2)

    if "sp" in cfg.receivers:
        t0 = time.time()
        sp_models = {}
        dsp, xsp = _superimposed(S, cfg, rx, rng, sigma2, acq, P_cap, P_known, pay, sp_models)
        tally("sp", dsp, xsp, t0, "S")
        record("sp", models=sp_models)
    elif "rng:sp" in cfg.receivers:
        for b in range(B):
            pay.symbols(("S", b), S.N)
        awgn(rng, (B, S.N), sigma2)

    run_track = any(r in cfg.receivers for r in ("openloop", "track", "track-hybrid", "track-legacy", "track-keep",
                                                  "track-validate", "track-valsplit", "track-rollback",
                                                  "track-keepsplit"))
    if run_track:
        t0 = time.time()
        paths0, h0 = acq.run(Y[:Bp], P_cap, P_known, sigma2=sigma2)
        t_acq = time.time() - t0
        res["acq"] = [(p[0], p[1], float(abs(g))) for p, g in zip(paths0, h0)]
        codec = codec_da if cfg.decision == "decoded" else None
        if "openloop" in cfg.receivers:
            # the proposed receiver's own processing of the Bp pilot blocks (acquisition,
            # decoding, re-acquisition, refit); its final state is then frozen and the
            # remaining blocks are detected by pure extrapolation (Lemma 1), no feedback
            t1 = time.time()
            T = mkT()
            d0, _ = T.run_full(Y[:Bp], "P" * Bp, paths0, h0, sigma2, codec=codec)
            fp, fh = T.final
            e = ([p[0] for p in fp], [p[1] for p in fp], fh)
            dd = detect_frame(S, Y, kinds, lambda b: e, sigma2, mod=cfg.mod)
            tally("openloop", d0 + dd[Bp:], x, t1)
            timing["openloop"] += t_acq
        # proposed: strict (trusted aperture); ablation: hybrid (failed blocks kept with soft symbols)
        variants = (("track", "strict", cfg.trk_policy, cfg.trk_split), ("track-hybrid", "hybrid", cfg.trk_policy, cfg.trk_split),
                    ("track-legacy", "strict", "legacy", False), ("track-keep", "strict", "keep", False),
                    ("track-validate", "strict", "validate", False), ("track-valsplit", "strict", "validate", True),
                    ("track-rollback", "strict", "rollback", False), ("track-keepsplit", "strict", "keep", True))
        for name, trust, pol, sp in variants:
            if name not in cfg.receivers:
                continue
            t1 = time.time()
            T = mkT(trust=trust)
            T.policy, T.split = pol, sp
            if cfg.decision == "hard":
                T.soft = False
            dets, traj = T.run_full(Y, kinds, paths0, h0, sigma2, codec=codec)
            T.traj_log = traj
            tally(name, dets, x, t1)
            timing[name] += t_acq
            record(name, T)
            if cfg.diag:
                res["diag-" + name] = diag(T, x, Yn if name == "track" else None)
            elif cfg.tp_dk is not None:          # two-path study: Doppler trajectory of the model
                res["traj-" + name] = [list(map(float, k)) for _, k, _ in traj]

    if "conv-da" in cfg.receivers or "genie-conv" in cfg.receivers:
        # conventional frame (pilot + guard in every block), same channel
        t0 = time.time()
        xc2 = build_frame(S, "P" * B, pay, "C2")
        Yc2 = rx(S, xc2) + awgn(rng, (B, S.N), sigma2)
        if "genie-conv" in cfg.receivers:
            tally("genie-conv", genie_dets(Yc2, "P" * B), xc2, t0, "C2")
        if "conv-da" in cfg.receivers:
            t0 = time.time()
            dets = []
            cmodels, csum = {}, None
            for b in range(B):
                # each block on its own (block-relative time), with the same data-aided
                # iterations as every other receiver: decode, re-acquire, refit, re-detect
                paths, h = acq.run(Yc2[b:b + 1], P_cap, P_known, sigma2=sigma2)
                Tb_ = mkT()
                d, _ = Tb_.run_full(Yc2[b:b + 1], "P", paths, h, sigma2, codec=codec_da)
                dets.append(d[0])
                m = Tb_.final_model.get(0)
                cmodels[b] = (m[0], m[1], 0) if m is not None else None
                csum = dict(Tb_.cnt) if csum is None else {k: csum[k] + v for k, v in Tb_.cnt.items()}
            tally("conv-da", dets, xc2, t0, "C2")
            if cfg.nmse:
                res["nmse-conv-da"] = nmse_of(cmodels)
            if cfg.nmse or cfg.det == "cg" or cfg.diag:
                res["cnt-conv-da"] = csum
    elif "rng:conv-da" in cfg.receivers:
        build_frame(S, "P" * B, pay, "C2"); awgn(rng, (B, S.N), sigma2)

    # superimposed pilot in every block, processed by the same multi-block tracker and
    # acquired from the first K blocks: (name, pilot fraction, K); variants with the same
    # pilot fraction share one transmitted frame
    spv = [(r, cfg.sp_eps if cfg.spt_eps is None else cfg.spt_eps, int(r[8:]), cfg.spt_M)
           for r in cfg.receivers if r.startswith("sp-track") and r[8:].isdigit()]
    if "sp-track" in cfg.receivers:
        spv.append(("sp-track", cfg.sp_eps if cfg.spt_eps is None else cfg.spt_eps, max(1, int(cfg.sp_acq_blocks)),
                    cfg.spt_M))
    if "sp-track-ll" in cfg.receivers:
        spv.append(("sp-track-ll", cfg.spl_eps, cfg.spl_K, cfg.spl_M))
    frames_sp = {}
    for name, eps, Kb, M in spv:
        if (eps, M) not in frames_sp:
            a_d = np.sqrt(1 - eps)
            if M == 1:
                n1 = sum(1 for key in frames_sp if key[1] == 1)
                tag = "ST" if not n1 else f"ST{n1}"
            else:
                tag = f"STM{M}_{len(frames_sp)}"
            d = np.stack([pay.symbols((tag, b), S.N) for b in range(B)])
            xs = a_d * d
            if M == 1:
                xs[:, S.m0] += np.sqrt(eps * S.N)
            else:
                xs += sp_pilot(S, eps, M)[None, :]
            frames_sp[(eps, M)] = (tag, d, rx(S, xs) + awgn(rng, (B, S.N), sigma2))
        tag, d, Ys = frames_sp[(eps, M)]
        t1 = time.time()
        Ep0 = S.Ep; S.Ep = eps * S.N
        paths, h = sp_acquirer(S, acq, M).run(Ys[:Kb], P_cap, P_known)   # CFAR level measured: data + noise
        S.Ep = Ep0
        Tsp = mkT()
        dets, _ = Tsp.run_full(Ys, "S" * B, paths, h, sigma2, codec=codec_da, sp_eps=eps, n_acq=Kb, sp_M=M)
        tally(name, dets, d, t1, tag)
        record(name, Tsp)

    for K in (2, 4, 8):
        names = [n for n in (f"interp{K}", f"ptrack{K}") if n in cfg.receivers]
        if not names:
            continue
        # periodic pilot blocks every K blocks, one transmitted frame for both receivers
        ik = "".join("P" if b % K == 0 else "D" for b in range(B))
        xi = build_frame(S, ik, pay, f"I{K}")
        Yi = rx(S, xi) + awgn(rng, (B, S.N), sigma2)
        paths, h = acq.run(Yi[:1], P_cap, P_known, sigma2=sigma2)
        if f"interp{K}" in cfg.receivers:
            # parameters tracked across the pilot blocks only, then every data block is
            # detected with that fit: non-causal parametric interpolation
            t0 = time.time()
            pb = np.array([b for b in range(B) if ik[b] == "P"])
            T = mkT()
            dp, _ = T.run_full(Yi[pb], "P" * len(pb), paths, h, sigma2, codec=codec_da, blocks_abs=pb, n_acq=1)
            fp, fh = T.final
            e = ([p[0] for p in fp], [p[1] for p in fp], fh)
            dd = detect_frame(S, Yi, ik, lambda b: e, sigma2, mod=cfg.mod)
            dets = []
            for b in range(B):
                if ik[b] == "P":
                    dets.append(dp[int(np.where(pb == b)[0][0])])
                else:
                    hd, zu, v, idx = dd[b]
                    dets.append((hd, zu, v, idx) + ((codec_da("D", zu, v)[0],) if codec_da else ()))
            tally(f"interp{K}", dets, xi, t0, f"I{K}")
        if f"ptrack{K}" in cfg.receivers:
            # periodic pilot blocks AND the proposed decision-directed tracker through
            # every block (causal); the later pilot blocks refresh the aperture
            t0 = time.time()
            Tpt = mkT()
            dets, _ = Tpt.run_full(Yi, ik, paths, h, sigma2, codec=codec_da, n_acq=1)
            tally(f"ptrack{K}", dets, xi, t0, f"I{K}")
            record(f"ptrack{K}", Tpt)

    if cfg.ofdm:
        t0 = time.time()
        So = ofdm_system(cfg)
        okinds = "T" * Bp + "D" * (B - Bp)
        xo = np.zeros((B, So.N), complex)
        for b in range(B):
            xo[b] = So.data_block(rng) if b < Bp else pay.symbols(("O", b), So.N)
        Yo = rx(So, xo) + awgn(rng, (B, So.N), sigma2)
        tb = np.arange(Bp)
        paths = known_block_acquire(So, Yo[:Bp], xo[:Bp], tb, P_cap, cfg.kappa_max, sigma2=sigma2)
        T = Tracker(So, soft=True, window=cfg.window, redetect=True,
                    est_delay=cfg.frac_delay, model_rho=cfg.model_rho,
                    reacq_every=cfg.reacq_every, kmax=cfg.kappa_max + 0.5, P_cap=P_cap,
                    aperture_res=cfg.aperture_res, reacq_level=cfg.reacq_level, trust="strict",
                    policy=cfg.trk_policy, split=cfg.trk_split, mod=cfg.mod, det=cfg.det,
                    cg_iters=cfg.cg_iters, excl=cfg.excl)
        paths, g, _ = T.refit(Yo[:Bp], xo[:Bp], tb, paths)
        codec = make_codec(bps) if (cfg.coded and cfg.decision == "decoded") else None
        if cfg.decision == "hard":
            T.soft = False
        dets, _ = T.run_full(Yo, okinds, paths, g, sigma2, xknown=xo, codec=codec)
        tally("ofdm-track", dets, xo, t0, "O")
        record("ofdm-track", T)

    # ---------------- added receivers (after every receiver above: the random
    # stream of the receivers above is unchanged) ----------------
    def sp_frame(eps, M, nsp, tag):
        """Superimposed pilot (energy eps*N on M chirps, data scaled by sqrt(1 - eps)) on the
        first nsp blocks; the other blocks carry data on all chirps at full energy."""
        d = np.stack([pay.symbols((tag, b), S.N) for b in range(B)])
        xs = d.copy()
        xs[:nsp] *= np.sqrt(1 - eps)
        xs[:nsp] += sp_pilot(S, eps, M)[None, :]
        return d, xs, "S" * nsp + "D" * (B - nsp)

    if "genie-sp" in cfg.receivers:
        # perfect CSI on the frame of 'sp-track' (pilot fraction and chirps of that receiver)
        t0 = time.time()
        eps = cfg.sp_eps if cfg.spt_eps is None else cfg.spt_eps
        d, xs, knd = sp_frame(eps, cfg.spt_M, B, "GS")
        Ys = rx(S, xs) + awgn(rng, (B, S.N), sigma2)
        tally("genie-sp", genie_dets(Ys, knd, sp=(eps, cfg.spt_M)), d, t0, "GS")

    spf = [(r, int(r[9:])) for r in cfg.receivers if r.startswith("spf-track") and r[9:].isdigit()]
    if "spf-track" in cfg.receivers:
        spf.append(("spf-track", cfg.spf_K))
    for name, K in spf:
        # pilot-sparse superimposed frame: superimposed pilot only in the first K blocks, which
        # are also the acquisition blocks; the proposed tracker through the frame; the
        # superimposed blocks stay in the aperture like embedded pilot blocks
        t0 = time.time()
        tag = "F" + str(K)
        d, xs, knd = sp_frame(cfg.spf_eps, cfg.spf_M, K, tag)
        Ys = rx(S, xs) + awgn(rng, (B, S.N), sigma2)
        Ep0 = S.Ep; S.Ep = cfg.spf_eps * S.N
        paths, h = sp_acquirer(S, acq, cfg.spf_M).run(Ys[:K], P_cap, P_known)
        S.Ep = Ep0
        Tf = mkT(keep_kinds="PS")
        dets, _ = Tf.run_full(Ys, knd, paths, h, sigma2, codec=codec_da, sp_eps=cfg.spf_eps, n_acq=K, sp_M=cfg.spf_M)
        tally(name, dets, d, t0, tag)
        record(name, Tf)
        if "genie-" + name in cfg.receivers:
            tally("genie-" + name, genie_dets(Ys, knd, sp=(cfg.spf_eps, cfg.spf_M)), d, t0, tag)

    if "ofdm-comb" in cfg.receivers or "genie-ofdm-comb" in cfg.receivers:
        # overhead-matched OFDM: the first block carries a guarded comb of ell_max + 1 pilot
        # tones (delays identified across tones, Doppler within each guarded response
        # region) and data on the remaining tones; then the proposed tracker
        t0 = time.time()
        So = ofdm_comb_system(cfg)
        okinds = "P" * Bp + "D" * (B - Bp)
        xo = np.zeros((B, So.N), complex)
        for b in range(B):
            if okinds[b] == "P":
                xo[b, So.data_idx] = pay.symbols(("OC", b), So.data_idx.size)
                xo[b] += So.pilot_vec
            else:
                xo[b] = pay.symbols(("OC", b), So.N)
        Yo = rx(So, xo) + awgn(rng, (B, So.N), sigma2)
        if "genie-ofdm-comb" in cfg.receivers:
            pil = np.zeros(So.N, bool); pil[So.zero_set] = True
            gd = []
            for b in range(B):
                H = _block_matrix_exact(So, ch, b, cfo=cfg.cfo, taps=cfg.taps,
                                        pn=(pn[b * Tb + So.Ncp:(b + 1) * Tb] if pn is not None else None))
                if okinds[b] == "P":
                    idx = So.data_idx
                    hd, _, _, _, zu, v = lmmse_soft(H, Yo[b], pil, So.pilot_vec, sigma2, idx, mod=cfg.mod)
                else:
                    idx = np.arange(So.N)
                    hd, _, _, _, zu, v = lmmse_soft(H, Yo[b], None, None, sigma2, idx, mod=cfg.mod)
                gd.append((hd, zu, v, idx))
            tally("genie-ofdm-comb", gd, xo, t0, "OC")
        if "ofdm-comb" in cfg.receivers:
            t0 = time.time()
            Ep0 = So.Ep
            ca = CombAcquirer(So)
            paths, h = ca.run(Yo[:Bp], P_cap, P_known, sigma2=sigma2)
            T = Tracker(So, soft=True, window=cfg.window, redetect=True, est_delay=cfg.frac_delay,
                        model_rho=cfg.model_rho, reacq_every=cfg.reacq_every, kmax=cfg.kappa_max + 0.5,
                        P_cap=P_cap, aperture_res=cfg.aperture_res, reacq_level=cfg.reacq_level, trust="strict",
                        policy=cfg.trk_policy, split=cfg.trk_split, mod=cfg.mod, det=cfg.det,
                        cg_iters=cfg.cg_iters, excl=cfg.excl)
            So.Ep = Ep0
            dets, _ = T.run_full(Yo, okinds, paths, h, sigma2, codec=codec_da)
            tally("ofdm-comb", dets, xo, t0, "OC")
            record("ofdm-comb", T)

    if "zheng" in cfg.receivers:
        t0 = time.time()
        zmodels = {}
        dz, xz = _zheng(S, cfg, rx, rng, sigma2, pay, zmodels)
        tally("zheng", dz, xz, t0, "Z")
        record("zheng", models=zmodels)

    res["timing"] = timing
    res["true"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ch.items()
                   if k in ("tau", "kappa", "rho", "born", "died", "drift")}
    if "gtraj" in ch:     # rms gain over the frame of each delay component
        res["true"]["h_abs"] = np.sqrt(np.mean(np.abs(ch["gtraj"][:, :B * Tb]) ** 2, axis=1)).tolist()
    else:
        res["true"]["h_abs"] = np.abs(ch["h"]).tolist()
    return res


def _block_matrix_exact(S, ch, b, cfo=0.0, taps=24, pn=None, time_domain=False):
    """Exact DAFT-domain matrix of block b under the physical channel of
    mbafdm.MBAFDM.channel (same interpolation kernel, Doppler rate, births, deaths,
    gain trajectories, CFO), built directly: CP insertion -> per-path delay filter ->
    absolute-time phase -> CP removal. Equals probing the channel with all N unit
    chirp vectors. time_domain=True returns the N x N time-domain block map instead."""
    N, Ncp = S.N, S.Ncp
    Tb = N + Ncp
    L = Tb
    n_abs = b * Tb + np.arange(L)                       # absolute indices of block b (incl. CP)
    C = np.zeros((L, N)); C[np.arange(L), (np.arange(L) - Ncp) % N] = 1.0   # CP insertion
    G = np.zeros((L, L), complex)
    died = ch.get("died")
    gtraj = ch.get("gtraj")
    for p in range(len(ch["tau"])):
        if ch["born"][p] > b:
            continue
        if died is not None and died[p] is not None and int(died[p]) <= b:
            continue
        t = float(ch["tau"][p])
        D = np.zeros((L, L))
        if abs(t - round(t)) < 1e-12:
            d = int(round(t))
            idx = np.arange(d, L)
            D[idx, idx - d] = 1.0
        else:
            k = np.arange(-taps, taps + 1) + int(np.floor(t))
            w = np.kaiser(2 * taps + 1, 8.0)
            gk = np.sinc(k - t) * w
            for kk, gg in zip(k, gk):
                if kk >= 0:
                    idx = np.arange(kk, L); D[idx, idx - kk] += gg
                else:
                    idx = np.arange(0, L + kk); D[idx, idx - kk] += gg
        if gtraj is not None:
            G += np.asarray(gtraj[p])[n_abs][:, None] * D
        else:
            ph = 2 * np.pi * (ch["kappa"][p] * n_abs + 0.5 * ch["rho"][p] * n_abs * n_abs / Tb) / N
            G += ch["h"][p] * (np.exp(1j * ph)[:, None] * D)
    if cfo:
        G = np.exp(1j * 2 * np.pi * cfo * n_abs / N)[:, None] * G
    Tm = G[Ncp:, :] @ C                                 # N x N time-domain block map
    if pn is not None:                                  # receiver oscillator phase of block b
        Tm = np.exp(1j * np.asarray(pn))[:, None] * Tm
    if time_domain:
        return Tm
    FA = S.daft(np.eye(N)).T
    return FA @ Tm @ FA.conj().T


def _genie_dense(S, ch, cfg, Y, kinds, sigma2):
    """Genie for any channel: block b's exact matrix (deterministic impairments
    included; random phase noise is not known to the genie)."""
    out = []
    pil = np.zeros(S.N, bool); pil[S.zero_set] = True
    xp = np.zeros(S.N, complex); xp[S.m0] = np.sqrt(S.Ep)
    for b, k in enumerate(kinds):
        H = _block_matrix_exact(S, ch, b, cfo=cfg.cfo)
        if k == "P":
            idx = S.data_idx
            hd, _, _, _, zu, v = lmmse_soft(H, Y[b], pil, xp, sigma2, idx)
        else:
            idx = np.arange(S.N)
            hd, _, _, _, zu, v = lmmse_soft(H, Y[b], None, None, sigma2, idx)
        out.append((hd, zu, v, idx))
    return out


def _genie_probe_matrix(S, ch, cfg, b):
    """Reference: probe the simulated channel with every unit chirp vector (tests)."""
    s = S.idaft(np.eye(S.N, dtype=complex))
    probes = np.concatenate([s[:, -S.Ncp:], s], 1)
    r = S.channel(probes, ch["tau"], ch["kappa"], ch["h"], rho=ch["rho"], born=ch["born"],
                  cfo=cfg.cfo, n0=b * (S.N + S.Ncp), died=ch.get("died"), gtraj=ch.get("gtraj"))
    return S.receive(r, 1)[:, 0, :].T


def _superimposed(S, cfg, rx, rng, sigma2, acq, P_cap, P_known, pay, models_out=None):
    """Superimposed-pilot AFDM, every block (adaptation of Zheng et al., IEEE Trans. Veh. Technol., 2025,
    and of the data-aided loop of D-GESBL, Luo et al., IEEE Trans. Commun., 2026).

    Data on all N chirps scaled by sqrt(1-eps) plus a pilot chirp m0 of energy
    eps*N. Per block: pilot-window acquisition under data interference, then
    `sp_iters` rounds of [LMMSE detection -> (decoding, CRC) -> data-aided
    re-acquisition of missed paths -> full-block parametric refit], using the
    same estimation machinery as the proposed tracker, so the comparison isolates
    the frame design rather than the estimator quality."""
    from mbtrack import apply_path
    B = cfg.B
    eps = cfg.sp_eps
    M = cfg.sp_M
    a_d = np.sqrt(1 - eps)
    Ep = eps * S.N
    xsp = sp_pilot(S, eps, M)
    d = np.stack([pay.symbols(("S", b), S.N) for b in range(B)])
    x = a_d * d
    if M == 1:
        x[:, S.m0] += np.sqrt(Ep)
    else:
        x += xsp[None, :]
    acq = sp_acquirer(S, acq, M)
    Y = rx(S, x) + awgn(rng, (B, S.N), sigma2)
    codec = make_codec(4 if cfg.mod == "16qam" else 2) if cfg.coded else None
    T = Tracker(S, est_delay=cfg.frac_delay, gn_iters=4, kmax=cfg.kappa_max + 0.5, P_cap=P_cap, mod=cfg.mod)
    idx = np.arange(S.N)
    dets = []
    for b in range(B):
        Ep0 = S.Ep
        S.Ep = Ep
        paths, h = acq.run(Y[b:b + 1], P_cap, P_known)          # CFAR level measured: data + noise
        S.Ep = Ep0
        kk = np.array([p[1] for p in paths]) if paths else np.zeros(0)
        g = np.asarray(h) * np.exp(-1j * 2 * np.pi * kk * b * S.beta)   # absolute-time gains
        paths = [(p[0], p[1], 0.0) for p in paths]
        for it in range(cfg.sp_iters + 1):
            H = channel_matrix(S, b, [p[0] for p in paths], [p[1] for p in paths], g)
            r = Y[b] - (H[:, S.m0] * np.sqrt(Ep) if M == 1 else H @ xsp)
            hd, xm, xv, _, zu, v = lmmse_soft(H * a_d, r, None, None, sigma2, idx, mod=cfg.mod)
            if it == cfg.sp_iters:
                if models_out is not None:
                    models_out[b] = (list(paths), np.asarray(g).copy(), b)
                det = (hd, zu, v, idx)
                if codec is not None:
                    det = det + (codec("D", zu, v)[0],)
                dets.append(det)
                break
            xs = xm
            if codec is not None:
                _, xr = codec("D", zu, v)
                if xr is not None:
                    xs = xr
            X = (a_d * xs)[None, :].astype(complex)
            if M == 1:
                X[0, S.m0] += np.sqrt(Ep)
            else:
                X[0] += xsp
            for _ in range(P_cap):                      # add paths the pilot window missed
                res = Y[b:b + 1] - sum(gg * apply_path(S, p[0], p[1], X, [b]) for p, gg in zip(paths, g)) \
                    if paths else Y[b:b + 1]
                lvl = float(np.mean(np.abs(res) ** 2))
                new = T.reacquire(Y[b:b + 1], X, [b], paths, g, lvl)
                if len(new) == len(paths):
                    break
                paths, g, _ = T.refit(Y[b:b + 1], X, [b], new)
            if paths:
                paths, g, _ = T.refit(Y[b:b + 1], X, [b], paths)
    return dets, d


def _zheng(S, cfg, rx, rng, sigma2, pay, models_out=None):
    """Superimposed pilots with the channel estimator of Zheng et al. (IEEE TVT, 2025),
    implemented as published: LMMSE estimate (their eq. (18)) of the gains on the integer
    delay-Doppler grid (delays 0..ell_max, Doppler indices -(alpha_max+xi)..alpha_max+xi,
    the pilot window of this design), prior C_h = I/|grid| (total channel power one) and
    effective-noise variance sigma_d^2 + N0 (their Lemma 2); a grid cell is kept if
    |h_t| > gamma, gamma = k sqrt(sigma_w^2 / sigma_p^2) in the first iteration and
    k sqrt(N0 / sigma_p^2) afterwards (eq. (21)); each later iteration re-estimates from
    y minus the detected data (eq. (29)). Detection and decoding are those of every other
    receiver here (LMMSE, CRC-gated re-encoded decisions, soft symbols otherwise) instead
    of their message passing. The strongest cell is always kept."""
    B, N = cfg.B, S.N
    eps, M = cfg.zh_eps, cfg.zh_M
    bps = 4 if cfg.mod == "16qam" else 2
    a_d = np.sqrt(1 - eps)
    xsp = sp_pilot(S, eps, M)
    d = np.stack([pay.symbols(("Z", b), N) for b in range(B)])
    x = a_d * d + xsp[None, :]
    Y = rx(S, x) + awgn(rng, (B, N), sigma2)
    codec = make_codec(bps) if cfg.coded else None
    a = S.alpha_max + S.xi
    grid = [(l, al) for l in range(S.ell_max + 1) for al in range(-a, a + 1)]
    sig_h2 = 1.0 / len(grid)
    sig_p2 = eps * N
    idx = np.arange(N)
    dets = []
    for b in range(B):
        Phi = np.stack([apply_path(S, l, al, xsp[None, :], [b])[0] for l, al in grid], 1)
        PhH = Phi.conj().T
        PP = PhH @ Phi

        prior = np.eye(len(grid)) / sig_h2 if cfg.zh_prior == "lmmse" else np.zeros((len(grid), len(grid)))

        def lmmse(yv, s_w2):
            return np.linalg.solve(PP / s_w2 + prior, PhH @ yv / s_w2)

        s_w2 = (1 - eps) + sigma2                       # sum_i sigma_hi^2 sigma_d^2 + N0
        hg = lmmse(Y[b], s_w2)
        gam = cfg.zh_k * np.sqrt(s_w2 / sig_p2)
        for it in range(cfg.zh_iters + 1):
            keep = np.abs(hg) > gam
            if not keep.any():
                keep[int(np.argmax(np.abs(hg)))] = True
            paths = [(float(grid[t][0]), float(grid[t][1]), 0.0) for t in np.flatnonzero(keep)]
            g = hg[keep]
            H = channel_matrix(S, b, [p[0] for p in paths], [p[1] for p in paths], g)
            r = Y[b] - H @ xsp
            hd, xm, xv, _, zu, v = lmmse_soft(H * a_d, r, None, None, sigma2, idx, mod=cfg.mod)
            if it == cfg.zh_iters:
                det = (hd, zu, v, idx)
                if codec is not None:
                    det = det + (codec("D", zu, v)[0],)
                dets.append(det)
                if models_out is not None:
                    models_out[b] = (paths, np.asarray(g), b)
                break
            xs = xm
            if codec is not None:
                _, xr = codec("D", zu, v)
                if xr is not None:
                    xs = xr
            # eq. (29): same LMMSE weights (C_w of Lemma 2) on y minus the detected data;
            # eq. (21): threshold now at the noise level (perfect cancellation assumed)
            hg = lmmse(Y[b] - H @ (a_d * xs), s_w2 if cfg.zh_noise == "lemma2" else sigma2)
            gam = cfg.zh_k * np.sqrt(sigma2 / sig_p2)
    return dets, d
