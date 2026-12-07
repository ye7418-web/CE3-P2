import numpy as np

# ---- 3GPP TR 38.901 TDL-C (NLOS، كل الـ taps Rayleigh) ----
# القيم مكتوبة من الذاكرة: راجعها مع Table 7.7.2-3 في TR 38.901
# أو مع nrTDLChannel / Sionna قبل ما تحط الأرقام في التقرير.
TDLC_DELAYS = np.array([
    0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.6560,
    0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105,
    4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523])
TDLC_POWERS_DB = np.array([
    -4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9,
    -7.7, -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2,
    -13.9, -13.9, -15.8, -17.1, -16, -15.7, -21.6, -22.8])

def tdlc_profile(ds_ns, fs):
    """delays (بالعينات) و powers (متطبّعة مجموعها 1) لـ TDL-C بـ delay spread = ds_ns"""
    d = np.round(TDLC_DELAYS * ds_ns * 1e-9 * fs).astype(int)
    p = 10**(TDLC_POWERS_DB / 10)
    return d, p / p.sum()

def exp_pdp_profile(rms_ns, fs, n_taps=12):
    """قناة P1: exponential power delay profile (للاستخدام لاحقًا)"""
    d = np.arange(n_taps)
    p = np.exp(-d / (rms_ns * 1e-9 * fs))
    return d, p / p.sum()

def doppler_hz(v_kmh, fc=3.5e9):
    return (v_kmh / 3.6) * fc / 3e8

def tap_gains(p, n_samples, fs, fd, n_paths=16):
    """كسب كل tap عبر الزمن: sum-of-sinusoids (Clarke). الشكل (n_taps, n_samples)"""
    t = np.arange(n_samples) / fs
    g = np.zeros((len(p), n_samples), complex)
    for i in range(len(p)):
        alpha = np.random.uniform(0, 2*np.pi, n_paths)
        phi = np.random.uniform(0, 2*np.pi, n_paths)
        ph = 2*np.pi*fd*np.outer(np.cos(alpha), t) + phi[:, None]
        g[i] = np.sqrt(p[i] / n_paths) * np.exp(1j*ph).sum(axis=0)
    return g

def apply_channel(x, d, g):
    """y[n] = sum_i g_i[n] * x[n - d_i]"""
    y = np.zeros_like(x)
    for i, di in enumerate(d):
        y[di:] += g[i, di:] * x[:len(x) - di]
    return y

def freq_response(d, g, cfg):
    """H[l, k] الحقيقية عند منتصف كل OFDM symbol (= perfect CSI). الشكل (n_sym, n_used)"""
    L = cfg.nfft + cfg.cp
    centers = np.arange(cfg.n_sym) * L + cfg.cp + cfg.nfft // 2
    k = cfg.used_bins()
    E = np.exp(-2j*np.pi*np.outer(d, k) / cfg.nfft)
    return g[:, centers].T @ E