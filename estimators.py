import os
import numpy as np
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, qam_demod, ofdm_mod, ofdm_demod, awgn
from channels import tdlc_profile, doppler_hz, tap_gains, apply_channel, freq_response

N_SLOTS = 80
SNR = np.arange(0, 31, 5)
PILOT_K = 4                          # pilot كل 4 subcarriers
PILOT_SYMS = np.array([0, 6, 13])    # 3 symbols بتغطي الـ slot (0..13)

def pilot_positions(cfg):
    ks = np.arange(0, cfg.n_used, PILOT_K)
    if ks[-1] != cfg.n_used - 1:
        ks = np.r_[ks, cfg.n_used - 1]
    ls = PILOT_SYMS[PILOT_SYMS < cfg.n_sym]
    return ls, ks

def interp_complex(x, xp, fp):
    return np.interp(x, xp, fp.real) + 1j*np.interp(x, xp, fp.imag)

def time_interp(Hf, ls, cfg):
    """linear interpolation في الزمن لكل subcarrier. Hf: (len(ls), n_used)"""
    out = np.zeros((cfg.n_sym, cfg.n_used), complex)
    t = np.arange(cfg.n_sym)
    for k in range(cfg.n_used):
        out[:, k] = interp_complex(t, ls, Hf[:, k])
    return out

def ls_estimate(Y, X, cfg):
    """LS عند الـ pilots ثم linear interpolation في التردد والزمن"""
    ls, ks = pilot_positions(cfg)
    Hp = Y[np.ix_(ls, ks)] / X[np.ix_(ls, ks)]
    f = np.arange(cfg.n_used)
    Hf = np.array([interp_complex(f, ks, Hp[i]) for i in range(len(ls))])
    return time_interp(Hf, ls, cfg), Hp

def lmmse_weights(cfg, d, p, snr_lin):
    """W = R_ap (R_pp + I/snr)^-1 ، الـ R من الـ PDP: R(dk) = sum_i p_i exp(-j2pi dk d_i / nfft)"""
    ls, ks = pilot_positions(cfg)
    allk = np.arange(cfg.n_used)
    def R(a, b):
        dk = (a[:, None] - b[None, :])[..., None]
        return (p * np.exp(-2j*np.pi*dk*d/cfg.nfft)).sum(axis=-1)
    Rpp = R(ks, ks)
    Rap = R(allk, ks)
    return Rap @ np.linalg.inv(Rpp + np.eye(len(ks))/snr_lin)

def lmmse_apply(Y, X, cfg, W):
    ls, ks = pilot_positions(cfg)
    Hp = Y[np.ix_(ls, ks)] / X[np.ix_(ls, ks)]
    return time_interp((W @ Hp.T).T, ls, cfg)

def lmmse_estimate(Y, X, cfg, d, p, snr_lin):
    """نفس التوقيع القديم (بيستخدمه cnn_est.py)"""
    return lmmse_apply(Y, X, cfg, lmmse_weights(cfg, d, p, snr_lin))

def run(ds_ns=300, v_kmh=3, M=4):
    cfg = OFDMConfig(mu=0, M=M)
    d, p = tdlc_profile(ds_ns, cfg.fs)
    fd = doppler_hz(v_kmh)
    ls, ks = pilot_positions(cfg)
    mask = np.ones((cfg.n_sym, cfg.n_used), bool)
    mask[np.ix_(ls, ks)] = False
    nb = cfg.n_sym * cfg.n_used * cfg.bps
    W = {s: lmmse_weights(cfg, d, p, 10**(s/10)) for s in SNR}   # بيتحسب مرة واحدة
    res = {k: np.zeros(len(SNR)) for k in
           ('ber_perfect', 'ber_ls', 'ber_lmmse', 'mse_ls', 'mse_lmmse')}
    nerr_bits = 0
    for _ in range(N_SLOTS):
        bits = np.random.randint(0, 2, nb)
        X = qam_mod(bits, cfg.M).reshape(cfg.n_sym, cfg.n_used)
        Xp = X.copy()
        Xp[np.ix_(ls, ks)] = 1.0
        x = ofdm_mod(Xp, cfg)
        g = tap_gains(p, len(x), cfg.fs, fd)
        rx = apply_channel(x, d, g)
        H = freq_response(d, g, cfg)
        bt = qam_demod(X[mask].reshape(-1), cfg.M)
        for j, s in enumerate(SNR):
            Y = ofdm_demod(awgn(rx, s), cfg)
            Hls, _ = ls_estimate(Y, Xp, cfg)
            Hmm = lmmse_apply(Y, Xp, cfg, W[s])
            for name, He in (('perfect', H), ('ls', Hls), ('lmmse', Hmm)):
                bh = qam_demod((Y / He)[mask].reshape(-1), cfg.M)
                res['ber_' + name][j] += np.sum(bh != bt)
            res['mse_ls'][j] += np.mean(np.abs(Hls - H)**2)
            res['mse_lmmse'][j] += np.mean(np.abs(Hmm - H)**2)
        nerr_bits += len(bt)
    for k in res:
        res[k] = res[k] / (nerr_bits if k.startswith('ber') else N_SLOTS)
    return res

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    np.random.seed(2)
    R = {}
    for v in (3, 120):
        print(f'TDL-C 300 ns, v={v} km/h ...', flush=True)
        R[v] = run(300, v)

    i20 = list(SNR).index(20)
    print('\nAt 20 dB:')
    for v in (3, 120):
        r = R[v]
        print(f"  {v:3d} km/h  MSE: LS={r['mse_ls'][i20]:.2e} LMMSE={r['mse_lmmse'][i20]:.2e} | "
              f"BER: perfect={r['ber_perfect'][i20]:.2e} LS={r['ber_ls'][i20]:.2e} LMMSE={r['ber_lmmse'][i20]:.2e}")

    plt.figure(figsize=(7, 5))
    for v, ls_ in ((3, '-'), (120, '--')):
        r = R[v]
        plt.semilogy(SNR, r['ber_perfect'], 'k' + ls_, label=f'perfect CSI, {v} km/h')
        plt.semilogy(SNR, r['ber_ls'], 'o' + ls_, color='C0', label=f'LS, {v} km/h')
        plt.semilogy(SNR, r['ber_lmmse'], 's' + ls_, color='C1', label=f'LMMSE, {v} km/h')
    plt.xlabel('SNR (dB)'); plt.ylabel('BER'); plt.grid(True, which='both'); plt.legend(fontsize=8)
    plt.title('BER with estimated channel (QPSK, TDL-C 300 ns)')
    plt.savefig('figures/a4_ber_estimators.png', dpi=150)

    plt.figure(figsize=(7, 5))
    for v, ls_ in ((3, '-'), (120, '--')):
        r = R[v]
        plt.semilogy(SNR, r['mse_ls'], 'o' + ls_, color='C0', label=f'LS, {v} km/h')
        plt.semilogy(SNR, r['mse_lmmse'], 's' + ls_, color='C1', label=f'LMMSE, {v} km/h')
    plt.xlabel('SNR (dB)'); plt.ylabel('Channel-estimation MSE'); plt.grid(True, which='both'); plt.legend()
    plt.title('Channel-estimation MSE (TDL-C 300 ns)')
    plt.savefig('figures/a4_mse_estimators.png', dpi=150)
    plt.show()