"""Soft LMMSE detection and parametric decision-directed slow-time tracking.

Per-path parametric model over the blocks b of an aperture A:
    y_b = sum_p h_p Phi_b(ell_p, kappa_p, rho_p) x_b + w_b,
    Phi_b = F_A  Delta_b(kappa, rho)  Pi(ell)  F_A^H,
with absolute-time Doppler phase (so the inter-block phase exp(j2pi kappa b beta)
is built in), Pi(ell) the band-limited circular (fractional) delay, and h_p
shared by all blocks in A.

`Tracker.refit` solves  min sum_{b in A} ||y_b - sum_p h_p Phi_b x_b||^2  by
variable projection (h eliminated by least squares) with Levenberg-damped
Gauss-Newton steps on the real per-path parameters (kappa; optionally ell and
rho), using the Kaufman Jacobian. x_b are known pilots/training and soft data
estimates E[x|y].
"""
from __future__ import annotations

import numpy as np

from mbafdm import MBAFDM


def _kt(N):
    k = np.arange(N)
    return np.where(k < N // 2, k, k - N)   # symmetric frequency index


def _shift(S, s, l, deriv=False):
    """Band-limited circular delay of s by l samples (integer -> exact roll)."""
    if not deriv and abs(l - round(l)) < 1e-12:
        return np.roll(s, int(round(l)), axis=-1)
    F = np.fft.fft(s, axis=-1)
    e = np.exp(-1j * 2 * np.pi * _kt(S.N) * l / S.N)
    out = np.fft.ifft(F * e, axis=-1)
    if not deriv:
        return out
    return out, np.fft.ifft(F * e * (-1j * 2 * np.pi * _kt(S.N) / S.N), axis=-1)


def apply_path(S: MBAFDM, l, k, X, blocks, rho=0.0, deriv=()):
    """Unit-gain path response for absolute block indices `blocks`.

    X: (len(blocks), N). deriv: subset of ('k', 'l', 'rho'); returns
    (y, {name: dy}) when deriv is non-empty. O(len(blocks) N log N).
    """
    s0 = S.idaft(X)
    if "l" in deriv:
        s, ds = _shift(S, s0, l, deriv=True)
    else:
        s = _shift(S, s0, l)
    Tb = S.N + S.Ncp
    n = np.arange(S.N)
    t = (np.asarray(blocks) * Tb + S.Ncp)[:, None] + n
    e = np.exp(1j * 2 * np.pi * (k * t + 0.5 * rho * t * t / Tb) / S.N)
    y = S.daft(s * e)
    if not deriv:
        return y
    d = {}
    if "k" in deriv:
        d["k"] = S.daft(s * e * (1j * 2 * np.pi * t / S.N))
    if "rho" in deriv:
        d["rho"] = S.daft(s * e * (1j * 2 * np.pi * 0.5 * t * t / (Tb * S.N)))
    if "l" in deriv:
        d["l"] = S.daft(ds * e)
    return y, d


def apply_path_adj(S: MBAFDM, l, k, Y, blocks, rho=0.0):
    """Adjoint of apply_path for unit gain: rows of Y are y_b; returns A Pi_l^H Delta_b^* A^H y_b."""
    s = S.idaft(Y)
    Tb = S.N + S.Ncp
    n = np.arange(S.N)
    t = (np.asarray(blocks) * Tb + S.Ncp)[:, None] + n
    s = s * np.exp(-1j * 2 * np.pi * (k * t + 0.5 * rho * t * t / Tb) / S.N)
    return S.daft(_shift(S, s, -l))


def _cg(Aop, bvec, iters, tol=1e-10):
    """Conjugate gradients for a Hermitian positive definite operator; returns (x, steps)."""
    x = np.zeros_like(bvec)
    r = bvec.copy()
    p = r.copy()
    rs = np.vdot(r, r).real
    b0 = np.sqrt(rs)
    k = 0
    for k in range(1, iters + 1):
        Ap = Aop(p)
        alpha = rs / np.vdot(p, Ap).real
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = np.vdot(r, r).real
        if np.sqrt(rs_new) <= tol * b0:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x, k


def lmmse_cg(Hop, HopH, N, y, sigma2, idx, x_known=None, iters=16, mod="qpsk"):
    """Matrix-free LMMSE: conjugate gradients on (H_d^H H_d + sigma2 I) z = H_d^H r with the
    operators Hop (x -> H x) and HopH (y -> H^H y). Per-symbol variances are replaced by
    their average: for exact LMMSE and unit-energy symbols E|z_i|^2 = mu_i, so the mean of
    |z_i|^2 over the block estimates the mean bias mu (no matrix inverse is formed)."""
    r = y - Hop(x_known) if x_known is not None else y

    def A(zd):
        x = np.zeros(N, complex)
        x[idx] = zd
        return HopH(Hop(x))[idx] + sigma2 * zd

    bvec = HopH(r)[idx]
    z, steps = _cg(A, bvec, iters)
    mu = float(np.clip(np.mean(np.abs(z) ** 2), 1e-6, 1 - 1e-9))
    zu = z / mu
    v = np.full(idx.size, (1 - mu) / mu)
    xm, xv, hard = soft_symbols(zu, v, mod)
    return hard, xm, xv, np.full(idx.size, mu / (1 - mu)), zu, v, steps


def path_ops(S: MBAFDM, b, paths, h, scale=1.0):
    """(H, H^H) of the parametric model for block b as matrix-free operators on length-N vectors."""
    def Hop(x):
        x = np.asarray(x, complex)[None, :]
        return scale * sum(g * apply_path(S, p[0], p[1], x, [b], rho=(p[2] if len(p) > 2 else 0.0))[0]
                           for p, g in zip(paths, h)) if len(paths) else np.zeros(S.N, complex)

    def HopH(y):
        y = np.asarray(y, complex)[None, :]
        return np.conj(scale) * sum(np.conj(g) * apply_path_adj(S, p[0], p[1], y, [b], rho=(p[2] if len(p) > 2 else 0.0))[0]
                                    for p, g in zip(paths, h)) if len(paths) else np.zeros(S.N, complex)
    return Hop, HopH


_FA_CACHE: dict = {}


def _fa(S):
    key = (S.N, S.c1, S.c2)
    if key not in _FA_CACHE:
        _FA_CACHE[key] = S.daft(np.eye(S.N)).T
    return _FA_CACHE[key]


def channel_matrix_fft(S: MBAFDM, b, ells, kappas, h, rhos=None):
    """Same matrix built column-wise with the fast path operator (tests only;
    slower than BLAS at N=512)."""
    rhos = np.zeros(len(ells)) if rhos is None else rhos
    I = np.eye(S.N, dtype=complex)
    blocks = np.full(S.N, b)
    H = np.zeros((S.N, S.N), complex)
    for l, k, g, r in zip(ells, kappas, h, rhos):
        H += g * apply_path(S, l, k, I, blocks, rho=r)   # row m = response to e_m
    return H.T


def channel_matrix(S: MBAFDM, b, ells, kappas, h, rhos=None):
    """Dense DAFT-domain matrix of block b under the parametric model
    (explicit F_A G F_A^H; fastest at N=512 with BLAS)."""
    Tb = S.N + S.Ncp
    n = np.arange(S.N)
    t = b * Tb + S.Ncp + n
    rhos = np.zeros(len(ells)) if rhos is None else rhos
    G = np.zeros((S.N, S.N), complex)
    I = np.eye(S.N)
    for l, k, g, r in zip(ells, kappas, h, rhos):
        ph = g * np.exp(1j * 2 * np.pi * (k * t + 0.5 * r * t * t / Tb) / S.N)
        G += ph[:, None] * _shift(S, I.T, l).T
    FA = _fa(S)
    return FA @ G @ FA.conj().T


def soft_symbols(zu, v, mod="qpsk"):
    """Posterior mean, variance and hard decision of unit-energy QPSK or 16-QAM symbols
    observed as zu = x + n, n ~ CN(0, v)."""
    if mod == "16qam":
        from coding import qam16_soft
        return qam16_soft(zu, v)
    a = np.sqrt(2) / v
    xm = (np.tanh(a * zu.real) + 1j * np.tanh(a * zu.imag)) / np.sqrt(2)
    xv = 1 - np.abs(xm) ** 2
    hard = (np.where(zu.real >= 0, 1, -1) + 1j * np.where(zu.imag >= 0, 1, -1)) / np.sqrt(2)
    return xm, xv, hard


def lmmse_soft(H, y, known_mask, x_known, sigma2, idx, mod="qpsk"):
    """LMMSE on positions idx after removing known entries.

    Returns (hard, soft_mean, soft_var, post_sinr, unbiased_z, unbiased_var)
    for unit-energy QPSK or 16-QAM.
    """
    r = y - H[:, known_mask] @ x_known[known_mask] if known_mask is not None and known_mask.any() else y
    Hd = H[:, idx]
    G = Hd.conj().T @ Hd
    Minv = np.linalg.inv(G + sigma2 * np.eye(idx.size))
    z = Minv @ (Hd.conj().T @ r)
    mu = np.clip(np.real(np.einsum("ij,ji->i", Minv, G)), 1e-6, 1 - 1e-9)
    zu = z / mu
    v = (1 - mu) / mu
    xm, xv, hard = soft_symbols(zu, v, mod)
    return hard, xm, xv, mu / (1 - mu), zu, v


class Tracker:
    def __init__(self, S: MBAFDM, soft=True, window=None, gn_iters=3, redetect=True,
                 est_delay=False, model_rho=False, reacq_every=0, reacq_window=8,
                 reacq_pfa=1e-3, kmax=None, P_cap=8, retries=2, aperture_res=True, reacq_level="residual",
                 trust="hybrid", policy="keep", split=False, split_pfa=1e-3, mod="qpsk", det="direct",
                 cg_iters=16, excl="window", keep_kinds="P", sched_data=False):
        self.S, self.soft, self.window = S, soft, window
        # sched_data: count only data blocks for the periodic re-acquisition schedule. Identical for frames
        # whose pilot blocks all come first; it differs for periodic pilots, whose scheduled blocks
        # (every R blocks) otherwise fall on their own pilot blocks and are skipped (held-out check only)
        self.sched_data = sched_data
        self.mod, self.det, self.cg_iters, self.excl = mod, det, cg_iters, excl
        # block kinds that stay in the aperture when their CRC fails (their pilot is known);
        # 'P' = embedded pilot blocks; the first-block superimposed frame adds 'S'
        self.keep_kinds = keep_kinds
        # operation counts (complexity accounting): block-evaluations of the path operator
        # and of its derivatives, least-squares sizes, re-acquisition FFTs, detections
        self.cnt = dict(apply=0, deriv=0, deriv_l=0, ls=0, ls_flops=0.0, gn_steps=0, gn_cm=0.0, reacq_calls=0,
                        reacq_fft=0, reacq_apply=0,
                        det_direct=0, det_cg=0, cg_steps=0, cg_paths=0)
        self.final_model = {}                          # b -> (paths, h) of the last detection of b
        self.gn_iters, self.redetect = gn_iters, redetect
        self.est_delay, self.model_rho = est_delay, model_rho
        self.reacq_every, self.reacq_window, self.reacq_pfa = reacq_every, reacq_window, reacq_pfa
        self.kmax = S.alpha_max + 0.5 if kmax is None else kmax
        self.P_cap = P_cap
        self.retries = retries
        self.merge_dl, self.merge_dk = 0.6, 0.3          # resolution-cell merge thresholds
        self.aperture_res = aperture_res                 # shrink Doppler thresholds with the aperture
        self.reacq_level = reacq_level                   # 'noise': sigma^2; 'residual': measured residual power
        # 'hybrid': a block whose CRC fails stays in the aperture with soft symbols;
        # 'strict': it is used only while that block is being retried, then excluded
        # (pilot blocks always stay: their pilot is known)
        self.trust = trust
        # strict mode, model proposed while a finally failing block was retried:
        #   'legacy'  : refit the proposal on the trusted blocks (no other check)
        #   'keep'    : as legacy, plus a refit after a successful retry and, with no
        #               trusted block in the window, the committed model is kept
        #   'validate': as keep, but the proposal replaces the committed model only if
        #               its trusted-only fit is better by a per-component penalty
        #   'rollback': always restore the committed model
        self.policy = policy
        # local one-versus-two-component test on the trusted aperture
        self.split, self.split_pfa = split, split_pfa
        self.n_split = 0                                 # accepted splits
        self.n_rollback = 0                              # rollbacks after a final CRC failure
        self.n_insert = 0                                # paths added by re-acquisition
        self.n_merge = 0                                 # merges of paths within one resolution cell

    def kappa_center(self, path, blocks):
        """Doppler of a (possibly drifting) path at the centre of an aperture:
        kappa + rho * t_c / T_b, with t_c the mean absolute sample time. Equal to
        kappa for constant-Doppler paths."""
        if len(path) < 3 or path[2] == 0.0:
            return path[1]
        Tb = self.S.N + self.S.Ncp
        tc = np.mean(np.atleast_1d(blocks)) * Tb + self.S.Ncp + self.S.N / 2
        return path[1] + path[2] * tc / Tb

    @staticmethod
    def span(blocks):
        """Time span of an aperture in blocks (contiguous: its length)."""
        b = np.atleast_1d(blocks)
        return int(b.max() - b.min() + 1) if b.size else 1

    # ---------- data-aided re-acquisition ----------
    def reacquire(self, Y, X, blocks, paths, h, sigma2, M=64):
        """Search the residual of the tracked model for one new path with the
        coherent multi-block cross-ambiguity, using X (pilots + decoded data) as
        a known signal. Zero-padded FFTs evaluate the Doppler axis on a 1/M grid.
        Returns the augmented path list (unchanged if no detection)."""
        S = self.S
        if len(paths) >= self.P_cap:
            return paths
        R = Y.copy()
        for (l, k, r), g in zip(paths, h):
            R -= g * apply_path(S, l, k, X, blocks, rho=r)
        self.cnt["reacq_calls"] += 1
        self.cnt["reacq_apply"] += len(paths) * len(np.atleast_1d(blocks))
        self.cnt["reacq_fft"] += (S.ell_max + 1) * len(np.atleast_1d(blocks))
        rt = S.idaft(R)                      # time-domain residual (unitary)
        st = S.idaft(X)
        Tb = S.N + S.Ncp
        Nf = S.N * M
        kg = np.fft.fftfreq(Nf, d=1.0 / S.N)  # kappa grid (subcarrier spacings)
        sel = np.abs(kg) <= self.kmax
        best = (0.0, None)
        E = np.sum(np.abs(st) ** 2)           # energy of the known signal over the window
        # the main lobe of every tracked path (one Doppler resolution cell either side)
        # is excluded before maximizing, so a tracked path cannot hide a new one
        span = self.span(blocks)
        dk_dup = 1.0 / (span * S.beta) if self.aperture_res else 1.0
        for l in range(S.ell_max + 1):
            q = np.conj(np.roll(st, l, axis=-1)) * rt            # (Bw, N)
            Fq = np.fft.fft(q, n=Nf, axis=-1)                    # sum_n q e^{-j2pi kappa n/N}
            t0 = (np.asarray(blocks) * Tb + S.Ncp)[:, None]
            c = np.sum(Fq * np.exp(-1j * 2 * np.pi * kg[None, :] * t0 / S.N), axis=0)
            sc = np.abs(c) ** 2 / E
            sc[~sel] = 0
            for p in paths:
                if abs(l - p[0]) < 1.0:
                    # exclusion centred on the path's Doppler at the window centre and
                    # widened by its drift across the window (no change for rho = 0)
                    rp = p[2] if len(p) > 2 else 0.0
                    sc[np.abs(kg - self.kappa_center(p, blocks)) < dk_dup + abs(rp) * span / 2] = 0
            i = int(np.argmax(sc))
            if sc[i] > best[0]:
                best = (sc[i], (float(l), float(kg[i])))
        # ~independent cells: Doppler resolution 1/(span*beta) over the searched range
        cells = (S.ell_max + 1) * (sel.sum() / M) * max(1.0, span * S.beta)
        lvl = sigma2 if self.reacq_level == "noise" else max(sigma2, float(np.mean(np.abs(R) ** 2)))
        thr = lvl * -np.log(self.reacq_pfa / cells)          # exp(1) tail of |c|^2/E
        if best[0] < thr:
            return paths
        l, k = best[1]
        self.n_insert += 1
        return paths + [(l, k, 0.0)]

    # ---------- local split test ----------
    def split_test(self, Y, X, blocks, paths, h, sigma2):
        """Try replacing each tracked component by two at +-1/(2 W beta) in Doppler
        (W: time span of the aperture) and refit; accept the largest cost reduction
        if it exceeds the residual-calibrated threshold of a 3-parameter addition.
        Returns (paths, h, accepted)."""
        S = self.S
        if len(paths) >= self.P_cap or not len(paths):
            return paths, h, False
        from scipy.stats import chi2
        _, _, c0 = self.refit(Y, X, blocks, paths, iters=0)
        n_obs = Y.size
        lvl = max(sigma2, c0)                                    # residual-calibrated level
        thr = 0.5 * lvl * chi2.isf(self.split_pfa / len(paths), 3)
        dk = 0.5 / (self.span(blocks) * S.beta)
        best = None
        for p, pa in enumerate(paths):
            l, k = pa[0], pa[1]
            r = pa[2] if len(pa) > 2 else 0.0
            trial = [q for i, q in enumerate(paths) if i != p] + [(l, k - dk, r), (l, k + dk, r)]
            n_merge = self.n_merge
            tp, th, c1 = self.refit(Y, X, blocks, trial)
            self.n_merge = n_merge                               # trial merges are not counted
            if len(tp) <= len(paths):
                continue                                         # the pair merged back
            gain = (c0 - c1) * n_obs
            if gain > thr and (best is None or gain > best[0]):
                best = (gain, tp, th)
        if best is None:
            return paths, h, False
        self.n_split += 1
        return best[1], best[2], True

    # ---------- parametric refit ----------
    def refit(self, Y, X, blocks, paths, iters=None, rows=None, box=None):
        """paths: list of (ell, kappa[, rho]). rows: optional chirp indices to
        regress on (e.g. the pilot window when X holds only the pilot).
        box: optional ((ell_lo, ell_hi), (kappa_lo, kappa_hi)) that every component
        must stay in. A regression on the pilot window alone observes only the paths
        whose response falls in the window; outside it, a gain is unconstrained.
        Returns (paths, h, mse)."""
        S = self.S
        P = len(paths)
        ell = np.array([p[0] for p in paths], float)
        kap = np.array([p[1] for p in paths], float)
        rho = np.array([p[2] if len(p) > 2 else 0.0 for p in paths], float)
        # The Doppler rate is identifiable only across several blocks: within one
        # block a quadratic phase trades off against kappa. Estimate it from 3 blocks on.
        rho_ok = self.model_rho and len(np.atleast_1d(blocks)) >= 3
        names = ["k"] + (["l"] if self.est_delay else []) + (["rho"] if rho_ok else [])
        sel = slice(None) if rows is None else rows
        y = Y[:, sel].reshape(-1)
        it = self.gn_iters if iters is None else iters

        def build(ell, kap, rho):
            cols, dcols = [], {nm: [] for nm in names}
            for p in range(P):
                c, d = apply_path(S, ell[p], kap[p], X, blocks, rho=rho[p], deriv=names)
                self.cnt["apply"] += len(np.atleast_1d(blocks))
                self.cnt["deriv"] += len(np.atleast_1d(blocks)) * len(names)
                if "l" in names:                       # the delay derivative needs one more inverse FFT
                    self.cnt["deriv_l"] += len(np.atleast_1d(blocks))
                cols.append(c[:, sel].reshape(-1))
                for nm in names:
                    dcols[nm].append(d[nm][:, sel].reshape(-1))
            return np.stack(cols, 1), {nm: np.stack(v, 1) for nm, v in dcols.items()}

        def solve(D):
            self.cnt["ls"] += 1
            self.cnt["ls_flops"] += float(D.shape[0]) * D.shape[1] ** 2
            g, *_ = np.linalg.lstsq(D, y, rcond=None)
            r = y - D @ g
            return g, r, np.vdot(r, r).real

        D, dD = build(ell, kap, rho)
        g, res, cost = solve(D)
        lam = 1e-3
        for _ in range(it):
            Q, _ = np.linalg.qr(D)
            self.cnt["gn_steps"] += 1
            # complex multiplications of this step's linear algebra (m rows, P paths, n parameters per path):
            # reduced QR with Q formed 2mP^2, projection J - Q(Q^H J) 2mnP^2, real normal equations
            # Jr^T Jr = 2m (nP)^2 real products = m n^2 P^2 / 2 complex
            m_, P_, n_ = D.shape[0], D.shape[1], len(names)
            self.cnt["gn_cm"] += float(m_) * P_ * P_ * (2 + 2 * n_ + n_ * n_ / 2)
            J = np.concatenate([dD[nm] * g[None, :] for nm in names], 1)
            J = J - Q @ (Q.conj().T @ J)
            Jr = np.concatenate([J.real, J.imag])
            rr = np.concatenate([res.real, res.imag])
            JTJ = Jr.T @ Jr
            grad = Jr.T @ rr
            improved = False
            while lam < 1e8:
                step = np.linalg.solve(JTJ + lam * np.diag(np.diag(JTJ) + 1e-12), grad)
                st = {nm: step[i * P:(i + 1) * P] for i, nm in enumerate(names)}
                kn = kap + st["k"]
                ln = np.clip(ell + st.get("l", 0.0), 0, S.Ncp)
                if box is not None:
                    ln, kn = np.clip(ln, *box[0]), np.clip(kn, *box[1])
                rn_ = rho + st.get("rho", 0.0)
                Dn, dDn = build(ln, kn, rn_)
                gn, rn, cn = solve(Dn)
                if cn < cost:
                    kap, ell, rho, D, dD, g, res, cost = kn, ln, rn_, Dn, dDn, gn, rn, cn
                    lam = max(lam / 3, 1e-9)
                    improved = True
                    break
                lam *= 5
            if not improved or np.max(np.abs(step)) < 1e-8:
                break
        out = [(float(ell[p]), float(kap[p]), float(rho[p])) for p in range(P)]
        # Two estimates inside one resolution cell (sub-sample delay, a fraction of a
        # Doppler bin) describe one path; keeping both makes the LS ill-conditioned
        # with large cancelling gains. Merge: keep the stronger and re-solve.
        if P > 1:
            # Doppler resolution sharpens with the aperture: ~1/(|A| beta) subcarrier spacings
            dk = self.merge_dk / self.span(blocks) if self.aperture_res else self.merge_dk
            kc = [self.kappa_center(out[q], blocks) for q in range(P)]
            span = self.span(blocks)
            for i in range(P):
                for j in range(i + 1, P):
                    # Doppler compared at the aperture centre, and the rate difference
                    # must not separate the pair across the aperture (rho = 0: unchanged)
                    if abs(ell[i] - ell[j]) < self.merge_dl and abs(kc[i] - kc[j]) < dk \
                            and abs(rho[i] - rho[j]) * span < dk:
                        drop = i if abs(g[i]) < abs(g[j]) else j
                        self.n_merge += 1
                        keep = [out[q] for q in range(P) if q != drop]
                        return self.refit(Y, X, blocks, keep, iters=iters, rows=rows, box=box)
        return out, g, cost / y.size

    # ---------- sequential receiver over a frame ----------
    def run_full(self, Y, kinds, paths, h, sigma2, xknown=None, codec=None, blocks_abs=None,
                 sp_eps=None, n_acq=None, sp_M=1):
        """kinds per block: 'P' pilot(+guard)+data, 'T' fully known training,
        'D' data on all chirps. Pilot/training blocks are detected with the
        acquisition estimate; each data block is predicted, detected, appended
        to the aperture, refit, and re-detected. Returns (dets, traj) with
        dets[b] = (hard, unbiased_z, unbiased_var, idx) or None for 'T'.

        codec(kind, zu, v) -> (info_bits, reencoded_symbols): if given, the
        regression uses re-encoded decoder output (decoder-aided tracking) and
        dets[b] gains the decoded bits as a 5th element."""
        S = self.S
        B = len(kinds)
        N = S.N
        A = np.arange(B) if blocks_abs is None else np.asarray(blocks_abs)   # absolute block index
        pil = np.zeros(N, bool); pil[S.zero_set] = True
        xp = np.zeros(N, complex); xp[S.m0] = np.sqrt(S.Ep)
        if getattr(S, "pilot_vec", None) is not None:   # multi-tone pilot (OFDM comb design)
            xp = np.asarray(S.pilot_vec, complex).copy()
        if sp_eps is not None:                      # superimposed-pilot blocks 'S'
            a_d = np.sqrt(1 - sp_eps)
            xsp = np.zeros(N, complex); xsp[S.m0] = np.sqrt(sp_eps * N)
            if sp_M > 1:                            # pilot energy shared by M equally spaced chirps
                pos = (S.m0 + np.arange(sp_M) * (N // sp_M)) % N
                xsp = np.zeros(N, complex); xsp[pos] = np.sqrt(sp_eps * N / sp_M)
        Xs = np.zeros((B, N), complex)
        dets = [None] * B
        traj = []
        paths = [tuple(p) + ((0.0,) if len(p) == 2 else ()) for p in paths]
        h = np.asarray(h, complex)

        def finish(b, idx, hd, xm, zu, v, xs):
            """Decoding, CRC and regression symbols (shared by both detectors)."""
            if codec is not None:
                bits, xr = codec(kinds[b] if kinds[b] != "S" else "D", zu, v)
                ok = xr is not None
                self.crc_ok[b] = ok
                if kinds[b] == "S":
                    return (hd, zu, v, idx, bits), xs + a_d * (xr if ok else (xm if self.soft else hd))
                xs[idx] = xr if ok else (xm if self.soft else hd)
                return (hd, zu, v, idx, bits), xs
            if kinds[b] == "S":
                return (hd, zu, v, idx), xs + a_d * (xm if self.soft else hd)
            xs[idx] = xm if self.soft else hd
            return (hd, zu, v, idx), xs

        def detect_cg(b):
            if kinds[b] == "T":
                return None, xknown[b]
            self.cnt["det_cg"] += 1
            Hop, HopH = path_ops(S, A[b], paths, h)
            if kinds[b] == "S":
                idx = np.arange(N)
                r = Y[b] - Hop(xsp)
                Hs, HsH = path_ops(S, A[b], paths, h, scale=a_d)
                hd, xm, xv, _, zu, v, st = lmmse_cg(Hs, HsH, N, r, sigma2, idx, iters=self.cg_iters, mod=self.mod)
                xs = xsp.copy()
            elif kinds[b] == "P":
                idx = S.data_idx
                hd, xm, xv, _, zu, v, st = lmmse_cg(Hop, HopH, N, Y[b], sigma2, idx, x_known=xp,
                                                    iters=self.cg_iters, mod=self.mod)
                xs = xp.copy()
            else:
                idx = np.arange(N)
                hd, xm, xv, _, zu, v, st = lmmse_cg(Hop, HopH, N, Y[b], sigma2, idx, iters=self.cg_iters, mod=self.mod)
                xs = np.zeros(N, complex)
            self.cnt["cg_steps"] += st
            self.cnt["cg_paths"] += len(paths) * (2 * st + 2)
            return finish(b, idx, hd, xm, zu, v, xs)

        def detect(b):
            self.current_block = b                 # exposed for decoder hooks and tests
            self.final_model[b] = (list(paths), np.asarray(h).copy())
            if self.det == "cg":
                return detect_cg(b)
            self.cnt["det_direct"] += 1
            H = channel_matrix(S, A[b], [p[0] for p in paths], [p[1] for p in paths], h,
                               [p[2] for p in paths])
            if kinds[b] == "T":
                return None, xknown[b]
            if kinds[b] == "S":
                idx = np.arange(N)
                r = Y[b] - (H[:, S.m0] * xsp[S.m0] if sp_M == 1 else H @ xsp)
                hd, xm, xv, _, zu, v = lmmse_soft(H * a_d, r, None, None, sigma2, idx, mod=self.mod)
                xs = xsp.copy()
                if codec is not None:
                    bits, xr = codec("D", zu, v)
                    ok = xr is not None
                    xs = xs + a_d * (xr if ok else (xm if self.soft else hd))
                    self.crc_ok[b] = ok
                    return (hd, zu, v, idx, bits), xs
                xs = xs + a_d * (xm if self.soft else hd)
                return (hd, zu, v, idx), xs
            if kinds[b] == "P":
                idx = S.data_idx
                hd, xm, xv, _, zu, v = lmmse_soft(H, Y[b], pil, xp, sigma2, idx, mod=self.mod)
                xs = xp.copy()
            else:
                idx = np.arange(N)
                hd, xm, xv, _, zu, v = lmmse_soft(H, Y[b], None, None, sigma2, idx, mod=self.mod)
                xs = np.zeros(N, complex)
            if codec is not None:
                bits, xr = codec(kinds[b], zu, v)
                ok = xr is not None
                xs[idx] = xr if ok else (xm if self.soft else hd)
                self.crc_ok[b] = ok
                return (hd, zu, v, idx, bits), xs
            xs[idx] = xm if self.soft else hd
            return (hd, zu, v, idx), xs

        # leading blocks acquired jointly (default: all pilot/training blocks; an all-'S'
        # frame acquires on block 0; periodic pilots pass n_acq=1 so that every later
        # pilot block is refit and re-detected like a data block)
        n_known = n_acq if n_acq is not None else max(1, sum(1 for k in kinds if k in "PT"))
        self.crc_ok = np.ones(B, bool)
        self.trusted = np.ones(B, bool)            # blocks admitted to the aperture
        self.pred = {}                             # b -> (paths, h) used to first detect block b

        def reacq_loop(b, blocks):
            nonlocal paths, h
            wb = blocks if self.excl == "aperture" else blocks[blocks >= b + 1 - self.reacq_window]
            for _ in range(self.P_cap):
                new = self.reacquire(Y[wb], Xs[wb], A[wb], paths, h, sigma2)
                if len(new) == len(paths):
                    break
                paths, h, _ = self.refit(Y[blocks], Xs[blocks], A[blocks], new)

        self.degraded = np.zeros(B, bool)          # no trusted block left in the window
        for b in range(B):
            self.pred[b] = (list(paths), h.copy())
            committed = (list(paths), h.copy())        # state that predicted block b
            dets[b], Xs[b] = detect(b)
            if b + 1 < n_known:
                continue
            lo = 0 if self.window is None else max(0, b + 1 - self.window)
            blocks = np.array([q for q in range(lo, b + 1) if self.trusted[q] or q == b])
            last_known = b + 1 == n_known
            n_sched = (sum(1 for q in range(n_known, b + 1) if kinds[q] in "DS") if self.sched_data
                       else b + 1 - n_known)
            periodic = self.reacq_every and kinds[b] in "DS" and n_sched % self.reacq_every == 0
            for attempt in range(1 + (self.retries if codec is not None else 0)):
                paths, h, _ = self.refit(Y[blocks], Xs[blocks], A[blocks], paths)
                fitted_verified = bool(self.crc_ok[b])     # symbols of block b in this fit
                # data-aided re-acquisition: after the pilot block(s) are decoded (finds
                # weak paths the single-pilot search missed), periodically, and on CRC failure
                if self.reacq_every and (last_known or periodic or not self.crc_ok[b]):
                    reacq_loop(b, blocks)
                    if self.split and (periodic or last_known):
                        tb = blocks[[self.trusted[q] and (q != b or self.crc_ok[b]) for q in blocks]]
                        if tb.size:
                            paths, h, ok = self.split_test(Y[tb], Xs[tb], A[tb], paths, h, sigma2)
                            if ok:
                                paths, h, _ = self.refit(Y[blocks], Xs[blocks], A[blocks], paths)
                if kinds[b] == "T":
                    break
                if (self.redetect and (kinds[b] in "DS" or b >= n_known)) or not self.crc_ok[b] or last_known:
                    for bb in (range(lo, b + 1) if last_known else (b,)):
                        if kinds[bb] != "T":
                            dets[bb], Xs[bb] = detect(bb)
                if self.crc_ok[b]:
                    if not fitted_verified and self.policy != "legacy":
                        # passed only on re-detection: refit with its verified symbols before committing
                        paths, h, _ = self.refit(Y[blocks], Xs[blocks], A[blocks], paths)
                    break
            if self.trust == "strict" and not self.crc_ok[b] and kinds[b] in "DS" and kinds[b] not in self.keep_kinds:
                # failed block: leave the aperture; restore the committed model and refit it
                # on the trusted blocks of the window (none: keep it and flag degraded lock)
                self.trusted[b] = False
                tb = np.array([q for q in range(lo, b + 1) if self.trusted[q]])
                if not tb.size:
                    self.degraded[b] = True
                    if self.policy != "legacy":
                        paths, h = committed
                elif self.policy == "rollback":
                    paths, h, _ = self.refit(Y[tb], Xs[tb], A[tb], committed[0])
                    self.n_rollback += 1
                elif self.policy == "validate":
                    pp, hp, cp = self.refit(Y[tb], Xs[tb], A[tb], paths)
                    pc, hc, cc = self.refit(Y[tb], Xs[tb], A[tb], committed[0])
                    from scipy.stats import chi2
                    lvl = max(sigma2, cc)
                    pen = 0.5 * lvl * chi2.isf(self.split_pfa, 3) / Y[tb].size   # per component, per sample
                    if cp + pen * len(pp) <= cc + pen * len(pc):
                        paths, h = pp, hp
                    else:
                        paths, h = pc, hc
                        self.n_rollback += 1
                else:
                    paths, h, _ = self.refit(Y[tb], Xs[tb], A[tb], paths)
            traj.append((b, [p[1] for p in paths], h.copy()))
        self.final = (list(paths), np.asarray(h).copy())
        return dets, traj
