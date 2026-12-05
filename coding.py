"""Rate-1/2 K=7 convolutional code (133,171 octal), BICM with QPSK or 16-QAM, soft Viterbi.

One codeword per block: the block's data chirps carry bps*n_sym coded bits =
2*(n_info + 6) after zero-tail termination (bps = 2 for QPSK, 4 for 16-QAM). A
fixed random interleaver per codeword length spreads coded bits over chirps.
16-QAM uses the Gray mapping of 3GPP TS 38.211 (Sec. 5.1.4) and exact bit LLRs.
"""
from __future__ import annotations

import numpy as np

K = 7
G = (0o133, 0o171)
NS = 1 << (K - 1)


def _tables():
    nxt = np.zeros((NS, 2), int)
    out = np.zeros((NS, 2, 2), int)
    for s in range(NS):
        for u in range(2):
            reg = (u << (K - 1)) | s                 # newest bit at MSB
            for j, g in enumerate(G):
                out[s, u, j] = bin(reg & g).count("1") & 1
            nxt[s, u] = reg >> 1
    return nxt, out


NXT, OUT = _tables()
# predecessor tables for vectorised Viterbi
PRED = np.zeros((NS, 2), int)
PIN = np.zeros((NS, 2), int)
_cnt = np.zeros(NS, int)
for s in range(NS):
    for u in range(2):
        t = NXT[s, u]
        PRED[t, _cnt[t]] = s
        PIN[t, _cnt[t]] = u
        _cnt[t] += 1


def n_info_for(n_sym, bps=2):
    """Info bits carried by a block with n_sym symbols of bps coded bits each."""
    return bps * n_sym // 2 - (K - 1)


SQ10 = np.sqrt(10.0)
# 16-QAM, TS 38.211: I = (1 - 2 b0)(1 + 2 b2)/sqrt(10), Q = (1 - 2 b1)(1 + 2 b3)/sqrt(10)
_LV = np.array([1.0, 3.0, -1.0, -3.0]) / SQ10          # level of (sign bit, magnitude bit) = 00,01,10,11
_SB = np.array([0, 0, 1, 1])                             # sign bit of each level
_MB = np.array([0, 1, 0, 1])                             # magnitude bit of each level


def qam16_mod(c):
    b = np.asarray(c).reshape(-1, 4)
    return ((1 - 2 * b[:, 0]) * (1 + 2 * b[:, 2]) + 1j * (1 - 2 * b[:, 1]) * (1 + 2 * b[:, 3])) / SQ10


def _pam4_llr(z, v):
    """Exact LLRs (log P(0)/P(1)) of the sign and magnitude bits of a 4-PAM level
    observed in Gaussian noise of variance v/2 (complex variance v)."""
    m = -(z[:, None] - _LV[None, :]) ** 2 / v[:, None]
    from numpy import logaddexp
    s0 = logaddexp(m[:, 0], m[:, 1]); s1 = logaddexp(m[:, 2], m[:, 3])
    m0 = logaddexp(m[:, 0], m[:, 2]); m1 = logaddexp(m[:, 1], m[:, 3])
    return s0 - s1, m0 - m1


def qam16_llr(zu, v):
    v = np.broadcast_to(np.asarray(v, float), zu.shape)
    li_s, li_m = _pam4_llr(zu.real, v)
    lq_s, lq_m = _pam4_llr(zu.imag, v)
    out = np.empty((zu.size, 4))
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = li_s, lq_s, li_m, lq_m
    return out.reshape(-1)


def qam16_bits(x):
    """Coded bits (b0..b3 per symbol) of 16-QAM points."""
    xr, xi = np.real(x) * SQ10, np.imag(x) * SQ10
    b = np.stack([xr < 0, xi < 0, np.abs(xr) > 2, np.abs(xi) > 2], 1).astype(int)
    return b.reshape(-1)


def qam16_soft(zu, v):
    """Posterior mean, variance and nearest point of 16-QAM symbols (uniform prior)."""
    v = np.broadcast_to(np.asarray(v, float), zu.shape)
    out = []
    for z in (zu.real, zu.imag):
        m = -(z[:, None] - _LV[None, :]) ** 2 / v[:, None]
        w = np.exp(m - m.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        mu = w @ _LV
        out.append((mu, w @ _LV ** 2 - mu ** 2, _LV[np.argmin(np.abs(z[:, None] - _LV[None, :]), 1)]))
    (mi, vi, hi), (mq, vq, hq) = out
    return mi + 1j * mq, vi + vq, hi + 1j * hq


def encode(bits):
    bits = np.concatenate([bits, np.zeros(K - 1, int)])
    s = 0
    c = np.empty((bits.size, 2), int)
    for i, u in enumerate(bits):
        c[i] = OUT[s, u]
        s = NXT[s, u]
    return c.reshape(-1)


def viterbi(llr):
    """Max-log soft Viterbi. llr[i] = log P(c_i=0)/P(c_i=1). Returns info bits."""
    T = llr.size // 2
    L = llr.reshape(T, 2)
    sgn = 1 - 2 * OUT                                  # (NS, 2, 2): +1 for bit 0
    pm = np.full(NS, -np.inf); pm[0] = 0.0
    surv = np.zeros((T, NS), np.int8)
    # branch metric into state t from (PRED[t,j], PIN[t,j])
    for i in range(T):
        bm = 0.5 * np.sum(sgn[PRED, PIN] * L[i], axis=-1)   # (NS, 2)
        cand = pm[PRED] + bm
        j = np.argmax(cand, axis=1)
        pm = cand[np.arange(NS), j]
        surv[i] = j
    s = 0                                              # zero-terminated
    u = np.empty(T, int)
    for i in range(T - 1, -1, -1):
        j = surv[i, s]
        u[i] = PIN[s, j]
        s = PRED[s, j]
    return u[: T - (K - 1)]


CRC_POLY = 0x1021  # CRC-16-CCITT


def crc16(bits):
    reg = 0xFFFF
    for b in bits:
        top = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= CRC_POLY
    return np.array([(reg >> (15 - i)) & 1 for i in range(16)], int)


class BlockCode:
    """Per-block codec for a given number of QPSK (bps = 2) or 16-QAM (bps = 4)
    symbols. The info word ends with a CRC-16 over the payload, so k_payload = k - 16."""

    _perm: dict = {}

    def __init__(self, n_sym, bps=2):
        self.n_sym, self.bps = n_sym, bps
        self.k = n_info_for(n_sym, bps)
        self.k_payload = self.k - 16
        key = n_sym if bps == 2 else (n_sym, bps)         # QPSK interleavers unchanged
        if key not in BlockCode._perm:
            seed = 12345 + n_sym if bps == 2 else [12345 + n_sym, bps]
            BlockCode._perm[key] = np.random.default_rng(seed).permutation(bps * n_sym)
        self.perm = BlockCode._perm[key]

    def attach_crc(self, payload):
        return np.concatenate([payload, crc16(payload)])

    def check(self, info):
        return bool(np.array_equal(crc16(info[:-16]), info[-16:]))

    def modulate(self, info):
        c = encode(info)[self.perm]
        if self.bps == 4:
            return qam16_mod(c)
        b = c.reshape(-1, 2)
        return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / np.sqrt(2)

    def demod_decode(self, zu, v):
        if self.bps == 4:
            llr = qam16_llr(zu, v)
        else:
            llr = np.empty(2 * self.n_sym)
            llr[0::2] = 2 * np.sqrt(2) * zu.real / v
            llr[1::2] = 2 * np.sqrt(2) * zu.imag / v
        inv = np.empty_like(llr)
        inv[self.perm] = llr
        return viterbi(np.clip(inv, -50, 50))
