"""Standard and geometric channel models as per-path gain trajectories.

Every model returns the dictionary used by engine.simulate: delays `tau` (samples),
representative Doppler `kappa` and gain `h` (diagnostics only), and `gtraj`, the
complex gain of each delay component at every absolute receive sample of the frame,
which mbafdm.MBAFDM.channel and engine._block_matrix_exact apply exactly.

- cdl_channel: 3GPP TR 38.901 clustered delay line models CDL-A..E (Tables
  7.7.1-1..7.7.1-5; values as distributed with NVIDIA Sionna v0.19), SISO projection
  for a receiver moving horizontally in a random direction phi_v: ray (n, m) arrives
  with azimuth phi_n + c_ASA alpha_m and zenith theta_n + c_ZSA alpha_m (random
  coupling, Table 7.5-3 offsets alpha_m) and has Doppler
  kappa_max sin(theta) cos(phi - phi_v) subcarrier spacings; ray gains
  sqrt(P_n/20) with independent uniform phases; the LOS ray of CDL-D/E is specular.
  Rays of equal delay share one delay filter.
- cluster_channel: the reference sparse channel with every path replaced by a
  cluster of 20 rays at the 38.901 offsets scaled by the cluster angular spread
  c_ASA (degrees); c_ASA = 0 gives specular paths with Rayleigh gains.
- hst_channel: the reference sparse channel with geometric Doppler trajectories:
  path p is produced by a point (the remote radio head for p = 0, a scatterer
  otherwise) at lateral distance D_p from a straight track, so its Doppler is
  kappa_max cos(theta_p(t)), cos(theta_p) = (x_p - v t) / sqrt(D_p^2 + (x_p - v t)^2),
  the trajectory of the 3GPP high-speed-train scenario (TS 36.104 Annex B.3, eq. (B.3.2)).
"""
from __future__ import annotations

import numpy as np

# 3GPP TR 38.901 Table 7.5-3: ray offset angles within a cluster (unit rms spread)
RAY_OFFSETS = np.array([0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715,
                        0.5129, -0.5129, 0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481,
                        1.5195, -1.5195, 2.1551, -2.1551])

# 3GPP TR 38.901 Tables 7.7.1-1..7.7.1-5 (normalized delays, powers in dB, AOA and
# ZOA in degrees). For CDL-D/E the first entry is the specular LOS ray.
CDL = {
    "A": dict(los=0, cASA=11.0, cZSA=3.0,
              delays=[0.0, 0.3819, 0.4025, 0.5868, 0.461, 0.5375, 0.6708, 0.575, 0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.081, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586],
              powers=[-13.4, 0.0, -2.2, -4.0, -6.0, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7],
              aoa=[51.3, -152.7, -152.7, -152.7, 76.6, 76.6, 76.6, -1.8, -41.9, 94.2, 51.9, -115.9, 26.6, 76.6, -7.0, -23.0, -47.2, 110.4, 144.5, 155.3, 102.0, -151.8, 55.2],
              zoa=[125.4, 91.3, 91.3, 91.3, 94.0, 94.0, 94.0, 47.1, 56.0, 30.1, 58.8, 26.0, 49.2, 143.1, 117.4, 122.7, 123.2, 32.6, 27.2, 15.2, 146.0, 150.7, 156.1],
              ),
    "B": dict(los=0, cASA=22.0, cZSA=7.0,
              delays=[0.0, 0.1072, 0.2155, 0.2095, 0.287, 0.2986, 0.3752, 0.5055, 0.3681, 0.3697, 0.57, 0.5283, 1.1021, 1.2756, 1.5474, 1.7842, 2.0169, 2.8294, 3.0219, 3.6187, 4.1067, 4.279, 4.7834],
              powers=[0.0, -2.2, -4.0, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6, -3.0, -8.9, -9.0, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2, -9.8, -11.4, -14.9, -9.2, -11.3],
              aoa=[-173.3, -173.3, -173.3, 125.5, -88.0, 155.1, 155.1, 155.1, -89.8, 132.1, -83.6, 95.3, 103.7, -87.8, -92.5, -139.1, -90.6, 58.6, -79.0, 65.8, 52.7, 88.7, -60.4],
              zoa=[78.9, 78.9, 78.9, 63.3, 59.9, 67.5, 67.5, 67.5, 82.6, 66.3, 61.6, 58.0, 78.2, 82.0, 62.4, 78.0, 60.9, 82.9, 60.8, 57.3, 59.9, 60.1, 62.3],
              ),
    "C": dict(los=0, cASA=15.0, cZSA=7.0,
              delays=[0.0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.656, 0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523],
              powers=[-4.4, -1.2, -3.5, -5.2, -2.5, 0.0, -2.2, -3.9, -7.4, -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9, -13.9, -15.8, -17.1, -16.0, -15.7, -21.6, -22.8],
              aoa=[-101.0, 120.0, 120.0, 120.0, -127.5, 170.4, 170.4, 170.4, 55.4, 66.5, -48.1, 46.9, 68.1, -68.7, 81.5, 30.7, -16.4, 3.8, -13.7, 9.7, 5.6, 0.7, -21.9, 33.6],
              zoa=[87.6, 72.1, 72.1, 72.1, 70.1, 75.3, 75.3, 75.3, 67.4, 63.8, 71.4, 60.5, 90.6, 60.1, 61.0, 100.7, 62.3, 66.7, 52.9, 61.8, 51.9, 61.7, 58.0, 57.0],
              ),
    "D": dict(los=1, cASA=8.0, cZSA=3.0,
              delays=[0.0, 0.0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775, 4.042, 7.937, 9.424, 9.708, 12.525],
              powers=[-0.2, -13.5, -18.8, -21.0, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30.0, -27.7],
              aoa=[-180.0, -180.0, 89.2, 89.2, 89.2, 163.0, 163.0, 163.0, -137.0, 74.5, 127.7, -119.6, -9.1, -83.8],
              zoa=[81.5, 81.5, 86.9, 86.9, 86.9, 79.4, 79.4, 79.4, 78.2, 73.6, 78.3, 87.0, 70.6, 72.9],
              ),
    "E": dict(los=1, cASA=11.0, cZSA=7.0,
              delays=[0.0, 0.0, 0.5133, 0.544, 0.563, 0.544, 0.7112, 1.9092, 1.9293, 1.9589, 2.6426, 3.7136, 5.4524, 12.0034, 20.6419],
              powers=[-0.03, -22.03, -15.8, -18.1, -19.8, -22.9, -22.4, -18.6, -20.8, -22.6, -22.3, -25.6, -20.2, -29.8, -29.2],
              aoa=[-180.0, -180.0, 18.2, 18.2, 18.2, 101.8, 112.9, -155.5, -155.5, -155.5, -143.3, -94.7, 147.0, -36.2, -26.0],
              zoa=[80.4, 80.4, 80.4, 80.4, 80.4, 80.8, 86.3, 82.7, 82.7, 82.7, 82.9, 88.0, 81.0, 88.6, 78.3],
              ),
}


def _traj(kappas, gains, L, N):
    """Sum of rays with constant Doppler: g[n] = sum_m h_m exp(j 2 pi kappa_m n / N)."""
    n = np.arange(L)
    return np.exp(1j * 2 * np.pi * np.outer(n, np.asarray(kappas)) / N) @ np.asarray(gains)


def _group(taus, kaps, gains, L, N):
    """Rays of equal delay share one delay filter: one gain trajectory per delay."""
    taus = np.round(np.asarray(taus, float), 9)
    out_tau, out_g, out_k, out_h = [], [], [], []
    for t in np.unique(taus):
        sel = taus == t
        k, g = np.asarray(kaps)[sel], np.asarray(gains)[sel]
        out_tau.append(float(t))
        out_g.append(_traj(k, g, L, N))
        pw = np.abs(g) ** 2
        out_k.append(float(np.sum(pw * k) / max(pw.sum(), 1e-300)))     # power-weighted Doppler
        out_h.append(np.sqrt(pw.sum()))
    return out_tau, out_k, out_h, out_g


def cdl_channel(model, rng, kappa_max, ds_samples, L, N):
    t = CDL[model]
    delays = np.asarray(t["delays"], float) * ds_samples
    pw = 10 ** (np.asarray(t["powers"], float) / 10)
    pw = pw / pw.sum()                                   # unit total power
    phi_v = rng.uniform(0, 2 * np.pi)                    # horizontal direction of travel
    taus, kaps, gains = [], [], []
    first = 0
    if t["los"]:
        th, ph = np.radians(t["zoa"][0]), np.radians(t["aoa"][0])
        taus.append(delays[0]); kaps.append(kappa_max * np.sin(th) * np.cos(ph - phi_v))
        gains.append(np.sqrt(pw[0]) * np.exp(1j * rng.uniform(0, 2 * np.pi)))
        first = 1
    for c in range(first, len(delays)):
        a = np.radians(t["aoa"][c] + t["cASA"] * rng.permutation(RAY_OFFSETS))
        z = np.radians(t["zoa"][c] + t["cZSA"] * rng.permutation(RAY_OFFSETS))
        k = kappa_max * np.sin(z) * np.cos(a - phi_v)
        g = np.sqrt(pw[c] / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi, 20))
        taus += [delays[c]] * 20; kaps += list(k); gains += list(g)
    tau, kap, h, gtraj = _group(taus, kaps, gains, L, N)
    P = len(tau)
    return dict(tau=np.array(tau), kappa=np.array(kap), h=np.array(h, complex), rho=np.zeros(P),
                born=np.zeros(P, int), gtraj=np.array(gtraj))


def cluster_channel(tau, theta, pw, asa_deg, rng, kappa_max, L, N):
    """Reference path p (delay tau_p, mean power pw_p, arrival angle theta_p) as a cluster
    of 20 rays at theta_p + asa * alpha_m with independent phases."""
    P = len(tau)
    gtraj, kap, h = [], [], []
    for p in range(P):
        a = theta[p] + np.radians(asa_deg) * RAY_OFFSETS
        k = kappa_max * np.cos(a)
        g = np.sqrt(pw[p] / 20) * np.exp(1j * rng.uniform(0, 2 * np.pi, 20))
        gtraj.append(_traj(k, g, L, N))
        kap.append(kappa_max * np.cos(theta[p])); h.append(gtraj[-1][0])
    return dict(tau=np.asarray(tau, float), kappa=np.array(kap), h=np.array(h, complex), rho=np.zeros(P),
                born=np.zeros(P, int), gtraj=np.array(gtraj))


def hst_channel(tau, h, dist, x0, kappa_max, v_samples, L, N):
    """Geometric Doppler trajectories. dist: lateral distances D_p; x0: along-track offsets
    at sample 0 (same unit as dist); v_samples: train advance per sample (same unit).
    kappa_p(n) = kappa_max (x0_p - v n) / sqrt(D_p^2 + (x0_p - v n)^2); the phase is its
    running sum, 2 pi / N per subcarrier spacing and sample."""
    n = np.arange(L)
    gtraj, kap, rho = [], [], []
    for p in range(len(tau)):
        x = x0[p] - v_samples * n
        k = kappa_max * x / np.sqrt(dist[p] ** 2 + x ** 2)
        ph = 2 * np.pi / N * np.concatenate([[0.0], np.cumsum(k[:-1])])
        gtraj.append(h[p] * np.exp(1j * ph))
        kap.append(float(k[0])); rho.append(float(k[-1] - k[0]))
    P = len(tau)
    return dict(tau=np.asarray(tau, float), kappa=np.array(kap), h=np.asarray(h, complex),
                rho=np.zeros(P), born=np.zeros(P, int), gtraj=np.array(gtraj), drift=np.array(rho))
