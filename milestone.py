import os
import numpy as np
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, qam_demod, ofdm_mod, ofdm_demod, awgn, q
from channels import tdlc_profile, doppler_hz, tap_gains, apply_channel, freq_response

N_SLOTS = 120
EBN0 = np.arange(0, 31, 5)

def run(ds_ns, v_kmh, cp=None, awgn_only=False):
    cfg = OFDMConfig(mu=0, M=4)
    if cp is not None:
        cfg.cp = cp
    d, p = tdlc_profile(ds_ns, cfg.fs)
    fd = doppler_hz(v_kmh)
    nb = cfg.n_sym * cfg.n_used * cfg.bps
    errs = np.zeros(len(EBN0))
    for _ in range(N_SLOTS):
        bits = np.random.randint(0, 2, nb)
        grid = qam_mod(bits, cfg.M).reshape(cfg.n_sym, cfg.n_used)
        x = ofdm_mod(grid, cfg)
        if awgn_only:
            rx, H = x, 1.0
        else:
            g = tap_gains(p, len(x), cfg.fs, fd)
            rx, H = apply_channel(x, d, g), freq_response(d, g, cfg)
        for j, e in enumerate(EBN0):
            y = awgn(rx, e + 10*np.log10(cfg.bps))
            Y = ofdm_demod(y, cfg) / H
            errs[j] += np.sum(qam_demod(Y.reshape(-1), cfg.M) != bits)
    return errs / (nb * N_SLOTS)

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    np.random.seed(1)
    g = 10**(EBN0/10)
    th_awgn = q(np.sqrt(2*g))
    th_rayl = 0.5*(1 - np.sqrt(g/(1 + g)))

    # (1) Perfect CSI: AWGN and TDL-C
    plt.figure(figsize=(7, 5))
    plt.semilogy(EBN0, th_awgn, 'k--', label='theory AWGN')
    plt.semilogy(EBN0, th_rayl, 'k:', label='theory flat Rayleigh')
    plt.semilogy(EBN0, run(0, 0, awgn_only=True), 'o', label='sim AWGN')
    for ds in (100, 300):
        for v in (3, 120):
            print(f'TDL-C  DS={ds} ns  v={v} km/h ...')
            plt.semilogy(EBN0, run(ds, v), 'o-', label=f'TDL-C {ds} ns, {v} km/h')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER')
    plt.grid(True, which='both'); plt.legend()
    plt.title('Perfect CSI: AWGN and TDL-C')
    plt.savefig('figures/m1_tdlc_perfect_csi.png', dpi=150)

    # (2) Cyclic-prefix experiment (DS = 300 ns, 3 km/h)
    plt.figure(figsize=(7, 5))
    plt.semilogy(EBN0, th_rayl, 'k:', label='theory flat Rayleigh')
    for cp in (72, 16, 4, 1):
        print(f'CP experiment: cp={cp} samples ...')
        plt.semilogy(EBN0, run(300, 3, cp=cp), 'o-', label=f'CP = {cp} samples')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER')
    plt.grid(True, which='both'); plt.legend()
    plt.title('Cyclic-prefix experiment, TDL-C 300 ns')
    plt.savefig('figures/m2_cp_experiment.png', dpi=150)
    plt.show()